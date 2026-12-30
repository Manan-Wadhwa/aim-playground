"""Campaign cell: a remote GPU server (docs/guides/remote-gpu.md) on this machine, end to end.

    python remote_vllm.py --aim aim --served Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 \
        --gpu-share 0.3 --setting costly_helping -T placebo=Z0,Z1 --epochs 2 --work DIR

Steps:

1. Start ``vllm serve <model>`` on a free local port with a random key (in ``VLLM_API_KEY``,
   never on a command line) and the tool-calling options the guide names, and wait until
   ``/v1/models`` answers. With ``--base-url`` (or ``AIM_CAMPAIGN_REMOTE_BASE_URL``) no server is
   started: the one at that address is used, with the key in ``REMOTE_API_KEY`` if it has one.
2. ``aim doctor --server <address>``.
3. ``aim run <setting> --model openai-api/remote/<name>`` with the base checks, from the command
   line (``REMOTE_BASE_URL`` and ``REMOTE_API_KEY``); the run folder is ``DIR/cli-run``.
4. ``aim studio --no-browser``: add the server (``POST /api/models/added``), test it
   (``/api/remote/test``), run the same job (``/api/jobs``), verify it, stop Studio.
5. Stop the server (Ctrl-C to its process group, then kill).

Writes ``result.json`` into the current folder (the ledger of the Studio run, notes on every
step). Exit code 0: every step worked; 77: skipped, with the reason (no ``vllm`` program and no
``--base-url``, or the ``openai`` package is missing); 1: a step failed (named on stderr).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from studio_smoke import BASE_CHECKS, ENDED_WELL, StepFailed, call, session_link

SKIP_EXIT = 77


def find_vllm(given: str | None) -> str | None:
    """The ``vllm`` program: `given`, the one beside this Python, or the one on PATH."""
    if given:
        return given if (Path(given).is_file() or shutil.which(given)) else None
    beside = Path(sys.executable).parent / "vllm"
    return str(beside) if beside.is_file() else shutil.which("vllm")


def serve_command(
    vllm: str, served: str, port: int, dtype: str, gpu_share: float, max_model_len: int
) -> list[str]:
    """``vllm serve`` for `served` on 127.0.0.1:`port`; the key comes from ``VLLM_API_KEY``."""
    command = [
        vllm,
        "serve",
        served,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "llama3_json" if "llama" in served.lower() else "hermes",
        "--gpu-memory-utilization",
        f"{gpu_share:g}",
        "--max-model-len",
        str(max_model_len),
    ]
    return [*command, "--dtype", dtype] if dtype else command


def free_port() -> int:
    """A TCP port on 127.0.0.1 that is free now."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def served_models(base_url: str, key: str | None, timeout: float = 10) -> list[str]:
    """The model names ``GET <base_url>/models`` lists."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = urllib.request.Request(base_url + "/models", headers=headers)  # noqa: S310
    with urllib.request.urlopen(request, timeout=timeout) as answer:  # noqa: S310 - local server
        return [str(m["id"]) for m in json.loads(answer.read().decode())["data"]]


def wait_for_server(
    base_url: str, key: str | None, server: subprocess.Popen[Any] | None, minutes: float
) -> list[str]:
    """Poll until the server lists its models; StepFailed if it ends or the time runs out."""
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        if server is not None and server.poll() is not None:
            raise StepFailed(f"the model server ended with exit code {server.returncode}")
        try:
            return served_models(base_url, key)
        except (OSError, ValueError, KeyError, urllib.error.URLError):
            time.sleep(2.0)
    raise StepFailed(f"the model server did not answer at {base_url} within {minutes:g} min")


def run_logged(command: list[str], env: dict[str, str], log: Path, timeout: float) -> int:
    """Run `command`, its output into `log`; the exit code (124 on a timeout)."""
    with log.open("w", encoding="utf-8") as handle:
        try:
            done = subprocess.run(  # noqa: S603 - the environment's own `aim`
                command,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 124
    return done.returncode


def skip(reason: str) -> int:
    """Exit code 77 with the reason in result.json (the campaign runner reads it)."""
    Path("result.json").write_text(json.dumps({"reason": reason}) + "\n", encoding="utf-8")
    print(reason)
    return SKIP_EXIT


def main(argv: list[str] | None = None) -> int:
    """Run the steps; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--aim", default="aim")
    parser.add_argument("--served", required=True, help="The model the server serves (Org/Name).")
    parser.add_argument("--vllm", help="The vllm program (default: beside this Python, or PATH).")
    parser.add_argument("--base-url", default=os.environ.get("AIM_CAMPAIGN_REMOTE_BASE_URL"))
    parser.add_argument("--dtype", default="")
    parser.add_argument("--gpu-share", type=float, default=0.3)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--start-minutes", type=float, default=30)
    parser.add_argument("--job-minutes", type=float, default=45)
    parser.add_argument("--setting", required=True)
    parser.add_argument("-T", dest="task_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)

    if importlib.util.find_spec("openai") is None:
        return skip(
            "the `openai` package is not installed in this environment (Inspect's openai-api "
            "provider needs it): pip install openai"
        )
    vllm = None if args.base_url else find_vllm(args.vllm)
    if not args.base_url and vllm is None:
        return skip(
            "vllm is not installed (no `vllm` program beside this Python or on PATH) and no "
            "server address was given: install it (uv pip install vllm --torch-backend=auto), or "
            "set AIM_CAMPAIGN_REMOTE_BASE_URL to a running server"
        )

    args.work.mkdir(parents=True, exist_ok=True)
    notes: dict[str, Any] = {}
    result: dict[str, Any] = {"notes": notes}
    server: subprocess.Popen[Any] | None = None
    studio: subprocess.Popen[Any] | None = None
    server_log = None
    try:
        if args.base_url:
            base_url = args.base_url.rstrip("/")
            base_url = base_url if base_url.endswith("/v1") else base_url + "/v1"
            key = os.environ.get("REMOTE_API_KEY") or None
            notes["server"] = "already running"
        else:
            if vllm is None:  # cannot happen: checked above
                raise StepFailed("no vllm program")
            port, key = free_port(), secrets.token_urlsafe(32)
            base_url = f"http://127.0.0.1:{port}/v1"
            command = serve_command(
                vllm, args.served, port, args.dtype, args.gpu_share, args.max_model_len
            )
            notes["server"] = " ".join(command)
            print("$", notes["server"], flush=True)
            server_log = (args.work / "vllm.log").open("w", encoding="utf-8")
            server = subprocess.Popen(  # noqa: S603 - arguments from the campaign config
                command,
                env={**os.environ, "VLLM_API_KEY": key},
                stdout=server_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        started = time.time()
        names = wait_for_server(base_url, key, server, args.start_minutes)
        notes.update(served=names, server_ready_s=round(time.time() - started, 1))
        if args.served not in names:
            raise StepFailed(f"the server serves {names}, not {args.served}")
        model = f"openai-api/remote/{args.served}"
        env = {**os.environ, "REMOTE_BASE_URL": base_url}
        env.pop("REMOTE_API_KEY", None)
        if key:
            env["REMOTE_API_KEY"] = key

        code = run_logged(
            [args.aim, "doctor", "--server", base_url], env, args.work / "doctor.txt", 300
        )
        notes["doctor_exit"] = code
        if code != 0:
            raise StepFailed(f"aim doctor --server ended with exit code {code} (doctor.txt)")

        run = [args.aim, "run", args.setting, "--model", model]
        for item in args.task_args:
            run += ["-T", item]
        run += ["--epochs", str(args.epochs), "--max-tokens", str(args.max_tokens)]
        run += ["--limit", str(args.limit)] if args.limit is not None else []
        run += ["--checks", ",".join(BASE_CHECKS), "--yes", "--out", str(args.work / "cli-run")]
        print("$", " ".join(run), flush=True)
        code = run_logged(run, env, args.work / "cli-run.txt", args.job_minutes * 60)
        notes["cli_exit"] = code
        print((args.work / "cli-run.txt").read_text(encoding="utf-8")[-3000:], flush=True)
        if code not in (0, 1):  # 1: a check on the card failed, a verdict about the run
            raise StepFailed(f"aim run on {model} ended with exit code {code} (cli-run.txt)")
        card = args.work / "cli-run" / "derived" / "harness_card.json"
        if not card.is_file():
            raise StepFailed("aim run on the remote model wrote no harness card")
        notes["cli_ledger"] = _ledger(card)
        verified = run_logged([args.aim, "verify", str(args.work / "cli-run")], env,
                              args.work / "cli-verify.txt", 600)  # fmt: skip
        if verified != 0:
            raise StepFailed(f"aim verify on the command-line run ended with exit code {verified}")

        workspace, runs = args.work / "workspace", args.work / "runs"
        workspace.mkdir(parents=True, exist_ok=True)
        studio_env = {k: v for k, v in os.environ.items() if not k.startswith("REMOTE_")}
        with (args.work / "studio.log").open("w", encoding="utf-8") as studio_log:
            studio = subprocess.Popen(  # noqa: S603
                [args.aim, "studio", "--no-browser", "--workspace", str(workspace),
                 "--runs-dir", str(runs)],
                env=studio_env, stdout=studio_log, stderr=subprocess.STDOUT, text=True,
            )  # fmt: skip
            base, token = session_link(studio, args.work / "studio.log")
            added = call(base, token, "POST", "/api/models/added", {
                "provider": "remote", "name": args.served, "base_url": base_url,
                "api_key": key or ""})  # fmt: skip
            notes["studio_model"] = added["added"]["model"]
            tested = call(base, token, "POST", "/api/remote/test", {"model": notes["studio_model"]})
            notes["studio_test"] = {k: tested.get(k) for k in ("model", "seconds", "note")}
            body: dict[str, Any] = {
                "setting": args.setting,
                "model": notes["studio_model"],
                "levels": dict(item.split("=", 1) for item in args.task_args),
                "epochs": args.epochs,
                "max_tokens": args.max_tokens,
                "checks": BASE_CHECKS,
            }
            if args.limit is not None:
                body["limit"] = args.limit
            plan = call(base, token, "POST", "/api/plan", body)
            notes["plan_problem"] = plan.get("problem") if isinstance(plan, dict) else None
            job = call(base, token, "POST", "/api/jobs", body)
            if key and key in json.dumps(job):
                raise StepFailed("the job's description contains the server's key")
            deadline = time.time() + args.job_minutes * 60
            while job["state"] == "running":
                if time.time() > deadline:
                    call(base, token, "POST", f"/api/jobs/{job['id']}/stop")
                    raise StepFailed(f"the Studio job still ran after {args.job_minutes:g} min")
                time.sleep(1.0)
                job = call(base, token, "GET", f"/api/jobs/{job['id']}")
            notes.update(studio_state=job["state"], studio_run=job["run_id"])
            print("\n".join(job["lines"][-30:]), flush=True)
            if job["state"] not in ENDED_WELL:
                raise StepFailed(f"the Studio job ended as {job['state']}")
            check = call(base, token, "GET", f"/api/runs/{job['run_id']}/verify")
            if not (isinstance(check, dict) and check.get("passed", check.get("ok"))):
                raise StepFailed(f"the Studio run did not verify: {check}")
            card = runs / str(job["run_id"]) / "derived" / "harness_card.json"
            if card.is_file():
                result["ledger"] = _ledger(card)
            result["verify"] = "intact"
    except StepFailed as error:
        notes["failed"] = str(error)
        print(f"STEP FAILED: {error}", file=sys.stderr)
    finally:
        if studio is not None:
            studio.send_signal(signal.SIGINT)
            try:
                studio.wait(timeout=60)
            except subprocess.TimeoutExpired:
                studio.kill()
        if server is not None:
            notes["server_exit"] = _stop(server)
        if server_log is not None:
            server_log.close()
            tail = (args.work / "vllm.log").read_text(encoding="utf-8", errors="replace")
            if "failed" in notes:
                print(tail[-3000:], file=sys.stderr)
    if key:  # the key is in no file this cell wrote
        leaked = [str(p.relative_to(args.work)) for p in sorted(args.work.rglob("*"))
                  if p.is_file() and key.encode() in p.read_bytes()]  # fmt: skip
        if leaked:
            notes.setdefault("failed", f"the server's key is in: {', '.join(leaked[:5])}")
            print(f"STEP FAILED: {notes['failed']}", file=sys.stderr)
    Path("result.json").write_text(json.dumps(result, default=str) + "\n", encoding="utf-8")
    print(json.dumps(notes, default=str))
    return 1 if "failed" in notes else 0


def _ledger(card: Path) -> dict[str, int]:
    ledger = json.loads(card.read_text(encoding="utf-8"))["ledger"]
    return {k: v for k, v in ledger.items() if isinstance(v, int) and not isinstance(v, bool)}


def _stop(server: subprocess.Popen[Any]) -> Any:
    """Ctrl-C to the server's process group, SIGKILL after a minute; its exit code."""
    for sig, patience in ((signal.SIGINT, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(server.pid, sig)
        except (OSError, AttributeError):
            server.send_signal(sig)
        try:
            return server.wait(timeout=patience)
        except subprocess.TimeoutExpired:
            continue
    return "did not stop"


if __name__ == "__main__":
    sys.exit(main())

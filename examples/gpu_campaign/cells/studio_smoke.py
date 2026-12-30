"""Campaign cell: `aim studio` without a browser: start it, run one job through its API, stop it.

    python studio_smoke.py --aim aim --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cuda:0 \
        --setting costly_helping -T placebo=Z0,Z1 --epochs 2 --max-tokens 128 --work DIR

Steps: start ``aim studio --no-browser`` on a free port, read the session link it prints, call
``/api/status`` and ``/api/plan``, start the run with ``POST /api/jobs`` (base checks only), wait
for the job, ask ``/api/runs/<id>/verify``, then stop the server with Ctrl-C and check that it
ends. The run folder is ``DIR/runs/<run id>``. Writes ``result.json`` into the current folder.
Exit code 0: every step worked; 1: a step failed (it is named on stderr).
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

LINK = re.compile(r"(http://[^\s/]+)/\?token=(\S+)")
BASE_CHECKS = ["parity", "ledger", "placebo", "noise_floor", "replay"]
ENDED_WELL = ("succeeded", "checks_failed")


class StepFailed(Exception):
    """A step of the smoke run did not work."""


def call(base: str, token: str, method: str, path: str, body: Any = None) -> Any:
    """One API call with the session token; the decoded JSON answer."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(  # noqa: S310 - http://127.0.0.1 only
        base + path,
        data=data,
        method=method,
        headers={"x-aim-studio-token": token, "content-type": "application/json", "origin": base},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as answer:  # noqa: S310
            return json.loads(answer.read().decode() or "null")
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")[:500]
        raise StepFailed(f"{method} {path}: HTTP {error.code}: {text}") from None


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--aim", default="aim")
    parser.add_argument("--model", required=True)
    parser.add_argument("-M", dest="model_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--setting", required=True)
    parser.add_argument("-T", dest="task_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--job-minutes", type=float, default=30)
    args = parser.parse_args(argv)

    workspace, runs = args.work / "workspace", args.work / "runs"
    workspace.mkdir(parents=True, exist_ok=True)
    log = (args.work / "studio.log").open("w+", encoding="utf-8")
    server = subprocess.Popen(  # noqa: S603 - arguments from the campaign config
        [
            args.aim,
            "studio",
            "--no-browser",
            "--workspace",
            str(workspace),
            "--runs-dir",
            str(runs),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    notes: dict[str, Any] = {}
    try:
        base, token = session_link(server, args.work / "studio.log")
        status = call(base, token, "GET", "/api/status")
        notes["version"] = status.get("version")
        body: dict[str, Any] = {
            "setting": args.setting,
            "model": args.model,
            "model_args": dict(item.split("=", 1) for item in args.model_args),
            "levels": dict(item.split("=", 1) for item in args.task_args),
            "epochs": args.epochs,
            "max_tokens": args.max_tokens,
            "checks": BASE_CHECKS,
        }
        if args.limit is not None:
            body["limit"] = args.limit
        plan = call(base, token, "POST", "/api/plan", body)
        notes["plan_keys"] = sorted(plan) if isinstance(plan, dict) else None
        job = call(base, token, "POST", "/api/jobs", body)
        print("job", job["id"], "run", job["run_id"], flush=True)
        deadline = time.time() + args.job_minutes * 60
        while job["state"] == "running":
            if time.time() > deadline:
                call(base, token, "POST", f"/api/jobs/{job['id']}/stop")
                raise StepFailed(f"the job was still running after {args.job_minutes:g} min")
            time.sleep(1.0)
            job = call(base, token, "GET", f"/api/jobs/{job['id']}")
        notes.update(state=job["state"], exit_code=job["exit_code"], run_id=job["run_id"])
        print("\n".join(job["lines"][-40:]), flush=True)
        if job["state"] not in ENDED_WELL:
            raise StepFailed(f"the job ended as {job['state']} (exit code {job['exit_code']})")
        verified = call(base, token, "GET", f"/api/runs/{job['run_id']}/verify")
        notes["verify"] = verified
        listed = [r["run_id"] for r in call(base, token, "GET", "/api/runs")["runs"]]
        if job["run_id"] not in listed:
            raise StepFailed("the finished run is not in /api/runs")
        intact = (
            bool(verified.get("passed", verified.get("ok")))
            if isinstance(verified, dict)
            else False
        )
        if not intact:
            raise StepFailed(f"/api/runs/{job['run_id']}/verify: {verified}")
    except StepFailed as error:
        notes["failed"] = str(error)
        print(f"STEP FAILED: {error}", file=sys.stderr)
    finally:
        server.send_signal(signal.SIGINT)
        try:
            notes["server_exit"] = server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            notes["server_exit"] = "killed: did not stop within 60 s of Ctrl-C"
            notes.setdefault("failed", "aim studio did not stop within 60 s of Ctrl-C")
            print("STEP FAILED: aim studio did not stop within 60 s of Ctrl-C", file=sys.stderr)
        log.close()
    run = runs / str(notes.get("run_id"))
    card = run / "derived" / "harness_card.json"
    result: dict[str, Any] = {"notes": notes}
    if card.is_file():
        ledger = json.loads(card.read_text(encoding="utf-8"))["ledger"]
        result["ledger"] = {
            k: v for k, v in ledger.items() if isinstance(v, int) and not isinstance(v, bool)
        }
        result["verify"] = "intact" if "failed" not in notes else None
    Path("result.json").write_text(json.dumps(result, default=str) + "\n", encoding="utf-8")
    print(json.dumps(notes, default=str))
    return 1 if "failed" in notes else 0


def _listening(base: str) -> bool:
    """Whether the server at ``http://host:port`` accepts a connection yet."""
    host, _, port = base.removeprefix("http://").rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=1):
            return True
    except OSError:
        return False


def session_link(server: subprocess.Popen[str], log: Path) -> tuple[str, str]:
    """The base URL and the session token from the link `aim studio` prints."""
    deadline = time.time() + 120
    while time.time() < deadline:
        match = LINK.search(log.read_text(encoding="utf-8", errors="replace"))
        if match and _listening(match[1]):  # the link can be printed before the port accepts
            return match[1], match[2]
        if server.poll() is not None:
            text = log.read_text(encoding="utf-8", errors="replace")[-600:]
            raise StepFailed(f"aim studio ended with exit code {server.returncode}: {text}")
        time.sleep(0.2)
    raise StepFailed("aim studio printed no session link within 120 s")


if __name__ == "__main__":
    sys.exit(main())

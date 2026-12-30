"""Remote GPU servers from the command line: `aim_playground.remote`, `aim run`, `aim doctor`.

The server is `_remote_server.FakeModelServer`, an OpenAI-compatible server on 127.0.0.1: no GPU
and no network beyond loopback.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from _remote_server import SERVED, FakeModelServer
from _studio import write_template
from click.testing import CliRunner

from aim_playground import remote
from aim_playground.cli import main

pytest.importorskip("openai", reason="Inspect's openai-api provider needs the [openai] extra")

KEY = "aimtest-LEAKCANARY-0123456789-abcdef"  # a fake key that must never surface
MODEL = f"openai-api/remote/{SERVED}"


def _files_with(folder: Path, needle: str) -> list[str]:
    hits = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and needle.encode() in path.read_bytes():
            hits.append(str(path.relative_to(folder)))
    return hits


def _aim(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(main, list(args))
    return result.exit_code, result.output


def test_remote_names_and_addresses():
    """CLI-105 A remote GPU server's model is openai-api/remote[-name]/<served name>: the service gives the variables Inspect reads (REMOTE_BASE_URL, REMOTE_COLAB_API_KEY), an address gets http:// and /v1 when left out, an address with a user name, a query or another scheme is refused, loopback is localhost, 127.x and ::1 only, and an address that is not loopback needs a key."""
    assert remote.is_remote(MODEL) and remote.service_of(MODEL) == "remote"
    assert remote.service_of("openai-api/remote-colab/m") == "remote-colab"
    for other in ("openai-api/together/m", "openai/gpt-4o", "hf/org/m", "openai-api/remote",
                  "openai-api/remoteish/m", "vllm/org/m", "aim/mock"):  # fmt: skip
        assert not remote.is_remote(other), other
    assert remote.model_id(SERVED) == MODEL and remote.model_name(MODEL) == SERVED
    assert remote.model_id("m", "colab") == remote.model_id("m", "remote-colab")
    assert remote.model_id("m", "colab") == "openai-api/remote-colab/m"
    for bad in (("m", "Co lab"), ("", None), ("a b", None), ("m", "x/y")):
        with pytest.raises(ValueError):
            remote.model_id(*bad)
    assert remote.env_names("remote") == ("REMOTE_BASE_URL", "REMOTE_API_KEY")
    assert remote.env_names("remote-colab") == ("REMOTE_COLAB_BASE_URL", "REMOTE_COLAB_API_KEY")
    assert remote.normalise_url("localhost:8000") == "http://localhost:8000/v1"
    assert remote.normalise_url(" https://gpu.example.com/v1/ ") == "https://gpu.example.com/v1"
    assert remote.normalise_url("http://[::1]:8000") == "http://[::1]:8000/v1"
    assert remote.normalise_url("http://10.0.0.5:11434/api/v1") == "http://10.0.0.5:11434/api/v1"
    for bad in ("", "ftp://x/v1", "http://user:pw@host/v1", "http://host/v1?key=abc", "http://",
                "http://a b/v1", "http://host:notaport/v1"):  # fmt: skip
        with pytest.raises(ValueError):
            remote.normalise_url(bad)
    for url, loop in (("http://localhost:8000/v1", True), ("http://127.0.0.1:1/v1", True),
                      ("http://[::1]:8000/v1", True), ("http://127.9.9.9/v1", True),
                      ("http://192.168.1.4:8000/v1", False), ("https://x.trycloudflare.com/v1", False),
                      ("http://localhost.example.com/v1", False)):  # fmt: skip
        assert remote.is_loopback(url) is loop, url
    assert remote.key_problem("http://localhost:8000/v1", False) is None
    assert remote.key_problem("https://gpu.example.com/v1", True) is None
    assert "needs an API key" in (remote.key_problem("https://gpu.example.com/v1", False) or "")
    assert remote.plain_http_note("https://gpu.example.com/v1") is None
    assert remote.plain_http_note("http://localhost:8000/v1") is None
    assert "unencrypted" in (remote.plain_http_note("http://192.168.1.4:8000/v1") or "")
    env = {"REMOTE_BASE_URL": "http://localhost:8000/v1", "REMOTE_COLAB_BASE_URL": "https://c.example/v1",
           "REMOTE_COLAB_API_KEY": KEY, "REMOTER_BASE_URL": "x", "OPENAI_BASE_URL": "y"}  # fmt: skip
    found = remote.configured(env)
    assert [(s["service"], s["key_present"]) for s in found] == [
        ("remote", False),
        ("remote-colab", True),
    ]
    assert KEY not in json.dumps(found)
    assert remote.run_problem("openai/gpt-4o", env={}) == (None, None)
    problem, _ = remote.run_problem(MODEL, env={})
    assert problem and "REMOTE_BASE_URL" in problem
    problem, _ = remote.run_problem(MODEL, env={"REMOTE_BASE_URL": "https://gpu.example.com"})
    assert problem and "REMOTE_API_KEY" in problem and "needs an API key" in problem
    problem, _ = remote.run_problem(MODEL, env={"REMOTE_BASE_URL": "http://u:p@h/v1"})
    assert problem and "user names" in problem
    assert remote.run_problem(MODEL, "http://localhost:8000/v1", env={}) == (None, None)
    problem, note = remote.run_problem(MODEL, env={"REMOTE_BASE_URL": "http://10.0.0.5:8000",
                                                   "REMOTE_API_KEY": KEY})  # fmt: skip
    assert problem is None and note and "unencrypted" in note


def test_remote_requests_against_a_server():
    """CLI-106 Against an OpenAI-compatible server on 127.0.0.1: the served models are listed, one tiny chat request is timed and names the model that answered, and a wrong or missing key, a wrong path, a server error, a closed port, a slow server (the timeout is kept) and an answer that is not a model list each give a plain reason without the key in it; `check` never raises."""
    with FakeModelServer(key=KEY, models=(SERVED, "other/model")) as server:
        assert remote.list_models(server.base_url, KEY) == [SERVED, "other/model"]
        once = remote.chat_once(server.base_url, SERVED, KEY)
        assert once["model"] == SERVED and once["reply"] == "OK" and once["latency_ms"] >= 0
        sent = server.chats()[-1]
        assert sent["auth"] == f"Bearer {KEY}" and sent["body"]["max_tokens"] == 4
        for key, why in ((None, "wants an API key"), ("wrong-key-0000000000", "refused the key")):
            with pytest.raises(remote.RemoteError, match=why) as caught:
                remote.list_models(server.base_url, key)
            assert KEY not in str(caught.value) and "wrong-key" not in str(caught.value)
        with pytest.raises(remote.RemoteError, match="usually ends in /v1"):
            remote.list_models(server.base_url.removesuffix("/v1"), KEY)
        good = remote.check(server.base_url, KEY)
        assert (
            good["reachable"]
            and good["models"] == [SERVED, "other/model"]
            and good["problem"] is None
        )
        closed = server.base_url
    gone = remote.check(closed, KEY)
    assert (
        not gone["reachable"]
        and "nothing answers" in gone["problem"]
        and KEY not in gone["problem"]
    )
    with FakeModelServer(status=500) as broken, pytest.raises(remote.RemoteError, match="HTTP 500"):
        remote.chat_once(broken.base_url, SERVED)
    with (
        FakeModelServer(delay=1.5) as slow,
        pytest.raises(remote.RemoteError, match=r"within 0\.3 seconds"),
    ):
        remote.list_models(slow.base_url, timeout=0.3)
    with FakeModelServer() as odd:
        odd.completion = lambda body: {"unexpected": True}  # type: ignore[method-assign]
        with pytest.raises(remote.RemoteError, match="not with a chat completion"):
            remote.chat_once(odd.base_url, SERVED)
        assert remote.list_models(odd.base_url) == [SERVED]  # no key set, none needed on loopback


def test_aim_run_on_a_remote_server(tmp_path, monkeypatch):
    """CLI-107 `aim run --model openai-api/remote/<name> --yes` with REMOTE_BASE_URL and REMOTE_API_KEY runs the design on the server: every call carries the key as a bearer token and the served model name, C4 parity and C6 replay pass, `aim verify` passes, and the key is in no file of the run folder (logs, run.json, receipt, card); the address may also come from -M base_url, and a server on this computer started without a key needs none."""
    scenario = write_template(tmp_path / "s")
    with FakeModelServer(key=KEY) as server:
        monkeypatch.setenv("REMOTE_BASE_URL", server.base_url)
        monkeypatch.setenv("REMOTE_API_KEY", KEY)
        out = tmp_path / "run"
        code, text = _aim("run", str(scenario), "--model", MODEL, "--yes", "--epochs", "1",
                          "--checks", "parity,replay", "--timeout", "30", "--out", str(out))  # fmt: skip
        assert code == 0, text
        chats = server.chats()
        assert len(chats) >= 8 and {c["auth"] for c in chats} == {f"Bearer {KEY}"}
        assert {c["body"]["model"] for c in chats} == {SERVED}
    assert KEY not in text
    card = json.loads((out / "derived" / "harness_card.json").read_text(encoding="utf-8"))
    assert MODEL in json.dumps(card)
    assert "parity (C4)                pass" in text and "replay (C6)                pass" in text
    assert _files_with(out, KEY) == [] and _files_with(out, KEY[:-4]) == []
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed" and MODEL in json.dumps(record)
    assert _aim("verify", str(out))[0] == 0
    with FakeModelServer() as keyless:  # e.g. behind an SSH tunnel: no key
        monkeypatch.delenv("REMOTE_BASE_URL")
        monkeypatch.delenv("REMOTE_API_KEY")
        code, text = _aim("run", str(scenario), "--model", MODEL, "-M", f"base_url={keyless.base_url}",
                          "--yes", "--epochs", "1", "--no-audit", "--limit", "2",
                          "--out", str(tmp_path / "run2"))  # fmt: skip
        assert code in (0, 1), text
        assert len(keyless.chats()) == 2


def test_aim_run_remote_refusals(tmp_path, monkeypatch):
    """CLI-108 `aim run` on a remote server's model stops with exit 2 before anything is written when the address is not set (naming REMOTE_BASE_URL), when the address is not this computer and no key is set (naming REMOTE_API_KEY and why), and without --yes (it says the server is yours and there is no API bill); --dry-run prints the plan with the problem as a note; a plain-http address elsewhere gets a warning; an unreachable server fails its samples within the retries instead of hanging."""
    scenario = write_template(tmp_path / "s")
    for name in ("REMOTE_BASE_URL", "REMOTE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    base = ("run", str(scenario), "--model", MODEL, "--epochs", "1", "--no-audit")
    code, text = _aim(*base, "--out", str(tmp_path / "a"))
    assert code == 2 and "own GPU server" in text and "--yes" in text and "paid model" not in text
    code, text = _aim(*base, "--yes", "--out", str(tmp_path / "a"))
    assert code == 2 and "REMOTE_BASE_URL" in text
    monkeypatch.setenv("REMOTE_BASE_URL", "https://gpu.example.com/v1")
    code, text = _aim(*base, "--yes", "--out", str(tmp_path / "a"))
    assert code == 2 and "needs an API key" in text and "REMOTE_API_KEY" in text
    assert not (tmp_path / "a").exists()
    code, text = _aim(*base, "--dry-run")
    assert code == 0 and "Note: " in text and "needs an API key" in text and "Dry run" in text
    monkeypatch.setenv("REMOTE_BASE_URL", "http://192.0.2.1:8000/v1")
    monkeypatch.setenv("REMOTE_API_KEY", KEY)
    code, text = _aim(*base, "--dry-run")
    assert code == 0 and "unencrypted" in text and KEY not in text
    with FakeModelServer() as server:
        closed = server.base_url
    monkeypatch.setenv("REMOTE_BASE_URL", closed)
    out = tmp_path / "down"
    code, text = _aim(*base, "--yes", "--limit", "1", "--timeout", "5", "--max-retries", "0",
                      "--out", str(out))  # fmt: skip
    assert code != 0 and KEY not in text
    assert _files_with(out, KEY) == []


def test_doctor_reports_remote_servers(monkeypatch):
    """CLI-109 `aim doctor` asks each remote GPU server the environment names (REMOTE_BASE_URL, REMOTE_<NAME>_BASE_URL) and each --server once what it serves: reachable with its models and latency, or NOT REACHABLE with the reason; a server elsewhere without a key is not contacted and named as needing one; the key is never printed; with none set it says so; the exit code is unchanged; --json carries the same rows."""
    for name in ("REMOTE_BASE_URL", "REMOTE_API_KEY", "REMOTE_COLAB_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    code, text = _aim("doctor")
    assert code == 0 and "Remote GPU servers" in text and "none set" in text
    with FakeModelServer(key=KEY) as server, FakeModelServer() as second:
        monkeypatch.setenv("REMOTE_BASE_URL", server.base_url)
        monkeypatch.setenv("REMOTE_API_KEY", KEY)
        monkeypatch.setenv("REMOTE_COLAB_BASE_URL", "https://colab.example.com")
        code, text = _aim("doctor", "--server", second.base_url.removesuffix("/v1"))
        assert code == 0 and KEY not in text
        assert f"{server.base_url}  reachable in" in text and f"serves {SERVED}" in text
        assert "REMOTE_COLAB_BASE_URL" in text and "Set REMOTE_COLAB_API_KEY" in text
        code, raw = _aim("doctor", "--json", "--server", second.base_url)
        rows = {r["variable"]: r for r in json.loads(raw)["remote_servers"]}
        assert KEY not in raw
        assert rows["REMOTE_BASE_URL"]["reachable"] and rows["REMOTE_BASE_URL"]["models"] == [
            SERVED
        ]
        assert not rows["REMOTE_COLAB_BASE_URL"]["reachable"]
        # the --server address is asked with REMOTE_API_KEY (the fake accepts any when it has none)
        assert rows["--server"]["reachable"] and second.seen[-1]["auth"] == f"Bearer {KEY}"
        monkeypatch.setenv("REMOTE_API_KEY", "wrong-key-000000000000")
        code, text = _aim("doctor", "--timeout", "2")
        assert code == 0 and "NOT REACHABLE: the server at" in text and "refused the key" in text
        assert "wrong-key" not in text
        closed = second.base_url
    monkeypatch.delenv("REMOTE_COLAB_BASE_URL")
    monkeypatch.setenv("REMOTE_BASE_URL", "not a url")
    code, text = _aim("doctor", "--server", closed)
    assert (
        code == 0
        and "nothing answers" in text
        and "NOT REACHABLE: give the server's address" in text
    )


def test_mech_refuses_a_model_behind_a_server():
    """CLI-110 An `aim mech` config whose model is behind a server (openai-api/remote/..., vllm/..., openai/...) is refused when the config is read: mech needs the weights in this process, and the message says to give the Hugging Face id and run it on the machine with the GPU."""
    from pydantic import ValidationError

    from aim_playground.mech.experiment.config import ModelSection

    assert ModelSection(id=SERVED).id == SERVED
    for bad in (MODEL, f"vllm/{SERVED}", "openai/gpt-4o"):
        with pytest.raises(ValidationError, match="weights in this process"):
            ModelSection(id=bad)

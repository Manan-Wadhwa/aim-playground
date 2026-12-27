"""Studio and a remote GPU server: add, list its models, test the connection, run on it.

The server is `_remote_server.FakeModelServer` on 127.0.0.1; no GPU is needed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from _remote_server import SERVED, FakeModelServer

pytest.importorskip("openai", reason="Inspect's openai-api provider needs the [openai] extra")

KEY = "aimtest-LEAKCANARY-0123456789-abcdef"  # a fake key that must never surface
MODEL = f"openai-api/remote/{SERVED}"


def _wait(client, job_id, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] != "running":
            return job
        time.sleep(0.3)
    raise AssertionError("the job did not finish")


def _files_with(folder: Path, needle: str) -> list[str]:
    return [str(p.relative_to(folder)) for p in sorted(folder.rglob("*"))
            if p.is_file() and needle.encode() in p.read_bytes()]  # fmt: skip


def test_add_a_remote_gpu_server(studio):
    """STUDIO-099 Models > Add model > Remote GPU server takes the server's address, the served model name and an optional key: the model is openai-api/remote/<name>, counted as not paid; the address gets /v1; the key is held in memory and reaches a run as REMOTE_API_KEY with REMOTE_BASE_URL (never model arguments), and the page sees at most its last four characters; an address that is not this computer is refused without a key, as are a missing address, one with a password in it and a second address under the same server name; a short name gives the server its own variables, and a second model of a server takes the first one's key."""
    kinds = {k["id"]: k for k in studio.client.get("/api/models").json()["kinds"]}
    assert kinds["remote"]["label"] == "Remote GPU server" and kinds["remote"]["paid"] is False
    form = {"provider": "remote", "name": SERVED, "base_url": "localhost:8000", "api_key": KEY}
    made = studio.client.post("/api/models/added", json=form)
    assert made.status_code == 201, made.text
    shown = made.json()["added"]
    assert shown["model"] == MODEL and shown["remote"] and not shown["paid"]
    assert shown["base_url"] == "http://localhost:8000/v1" and shown["note"] is None
    assert shown["key"] == {"present": True, "source": "kept in memory until Studio stops",
                            "ends_in": KEY[-4:]}  # fmt: skip
    assert KEY not in made.text and KEY[:-4] not in studio.client.get("/api/models").text
    env, secrets = studio.config.registry.run_env(MODEL)
    assert env == {"REMOTE_BASE_URL": "http://localhost:8000/v1", "REMOTE_API_KEY": KEY}
    assert secrets == [KEY]
    for bad, why in (
        ({**form, "base_url": ""}, "needs its address"),
        (
            {**form, "base_url": "https://gpu.example.com", "api_key": "", "service": "far"},
            "needs an API key",
        ),
        ({**form, "base_url": "http://user:pw@localhost:8000/v1"}, "user names and passwords"),
        ({**form, "base_url": "ftp://localhost/v1"}, "http:// or https://"),
        (
            {**form, "name": "other/model", "base_url": "http://localhost:9000/v1"},
            "already uses the server name",
        ),
        ({**form, "service": "Not OK"}, "short name"),
        ({**form, "name": "bad name"}, "model name"),
    ):
        refused = studio.client.post("/api/models/added", json=bad)
        assert refused.status_code == 400 and why in refused.json()["error"], (bad, refused.text)
        assert KEY not in refused.text
    # a second model of the same server takes its key; a second server has its own name
    again = studio.client.post(
        "/api/models/added", json={**form, "name": "other/model", "api_key": ""}
    )
    assert again.status_code == 201 and again.json()["added"]["key"]["ends_in"] == KEY[-4:]
    far = studio.client.post("/api/models/added", json={
        "provider": "remote", "name": SERVED, "service": "colab",
        "base_url": "https://abc.example.com", "api_key": "aimtest-second-key-0123456789"})  # fmt: skip
    assert far.status_code == 201, far.text
    assert far.json()["added"]["model"] == f"openai-api/remote-colab/{SERVED}"
    env, secrets = studio.config.registry.run_env(f"openai-api/remote-colab/{SERVED}")
    assert env == {"REMOTE_COLAB_BASE_URL": "https://abc.example.com/v1",
                   "REMOTE_COLAB_API_KEY": "aimtest-second-key-0123456789"}  # fmt: skip
    # plain http to another machine is allowed with a key, with a warning in plain words
    lan = studio.client.post("/api/models/added", json={
        "provider": "remote", "name": "m", "service": "lan", "base_url": "http://192.168.1.20:8000",
        "api_key": "aimtest-third-key-0123456789"})  # fmt: skip
    assert lan.status_code == 201 and "unencrypted" in lan.json()["added"]["note"]
    # a server on this computer needs no key: nothing secret goes to the run
    studio.client.delete("/api/models/added", params={"model": MODEL})
    studio.client.delete("/api/models/added", params={"model": "openai-api/remote/other/model"})
    local = studio.client.post("/api/models/added", json={**form, "api_key": ""})
    assert local.status_code == 201 and local.json()["added"]["key"]["present"] is False
    assert studio.config.registry.run_env(MODEL) == (
        {"REMOTE_BASE_URL": "http://localhost:8000/v1"},
        [],
    )


def test_remote_server_models_and_test_connection(studio):
    """STUDIO-100 Fetch from server (POST /api/remote/models) lists what the server serves and Test connection (POST /api/remote/test) sends one tiny request and reports the model that answered and the latency; both take the form's address and key or an added model (whose key Studio holds); a wrong or missing key, a model the server does not serve, a closed port and an address elsewhere without a key are refused in plain words; the key is in no answer."""
    with FakeModelServer(key=KEY, models=(SERVED, "other/model")) as server:
        address = server.base_url.removesuffix("/v1")
        listed = studio.client.post(
            "/api/remote/models", json={"base_url": address, "api_key": KEY}
        )
        assert listed.status_code == 200, listed.text
        assert listed.json() == {
            "base_url": server.base_url,
            "models": [SERVED, "other/model"],
            "note": None,
        }
        tested = studio.client.post(
            "/api/remote/test", json={"base_url": address, "api_key": KEY, "name": SERVED}
        )
        found = tested.json()
        assert tested.status_code == 200 and found["ok"] and found["model"] == SERVED
        assert isinstance(found["latency_ms"], int) and found["served"] == [SERVED, "other/model"]
        assert server.chats()[-1]["auth"] == f"Bearer {KEY}"
        first = studio.client.post("/api/remote/test", json={"base_url": address, "api_key": KEY})
        assert first.json()["asked"] == SERVED  # no name given: the first served model
        for body, why in (
            ({"base_url": address}, "wants an API key"),
            ({"base_url": address, "api_key": "aimtest-wrong-key-0123456789"}, "refused the key"),
            (
                {"base_url": address, "api_key": KEY, "name": "nope/model"},
                "does not serve nope/model",
            ),
            ({"base_url": "https://gpu.example.com"}, "needs an API key"),
            ({"base_url": "nonsense://x"}, "http:// or https://"),
            ({"base_url": address, "key_env": "lower"}, "UPPER_CASE"),
            ({}, "'base_url' must be text"),
            ({"model": "openai-api/remote/unknown"}, "not an added remote GPU server"),
        ):
            for path in ("/api/remote/test", "/api/remote/models"):
                if "does not serve" in why and path.endswith("models"):
                    continue
                refused = studio.client.post(path, json=body)
                assert refused.status_code in (400, 404) and why in refused.json()["error"], (
                    path,
                    body,
                    refused.text,
                )
                assert KEY not in refused.text and "wrong-key" not in refused.text
        # the studio's own page gets a refusal as 200 with the words, so the console stays clean
        soft = studio.client.post("/api/remote/test", json={"base_url": address},
                                  headers={"x-aim-soft-errors": "1"})  # fmt: skip
        assert soft.status_code == 200 and soft.json()["soft"] and "API key" in soft.json()["error"]
        # an added server is tested with the key Studio holds; the form may then leave the key out
        studio.client.post("/api/models/added", json={
            "provider": "remote", "name": SERVED, "base_url": address, "api_key": KEY})  # fmt: skip
        by_model = studio.client.post("/api/remote/test", json={"model": MODEL})
        assert by_model.status_code == 200 and by_model.json()["model"] == SERVED
        assert KEY not in by_model.text
        assert (
            studio.client.post("/api/remote/models", json={"base_url": address}).status_code == 200
        )
        closed = address
    down = studio.client.post("/api/remote/test", json={"model": MODEL})
    assert down.status_code == 400 and "nothing answers" in down.json()["error"]
    assert (
        studio.client.post(
            "/api/remote/models", json={"base_url": closed, "api_key": KEY}
        ).status_code
        == 400
    )


def test_run_on_a_remote_server_from_studio(studio, tmp_path):
    """STUDIO-101 A run of an added remote GPU server's model from Studio: the plan says it is free (your own server, no API bill) and needs no cap; the job is `aim run ... --yes` with no key and no address among its arguments; every request reaches the server with the key; the run folder is sealed and verifies; and the key is nowhere on disk (run folder, workspace, settings file) nor in the job's output or any answer of the API."""
    import shutil

    with FakeModelServer(key=KEY) as server:
        made = studio.client.post("/api/models/added", json={
            "provider": "remote", "name": SERVED, "base_url": server.base_url, "api_key": KEY})  # fmt: skip
        assert made.status_code == 201, made.text
        studio.client.put("/api/settings", json={"default_cost_cap": 3.0})
        body = {"scenario": "plea.yaml", "model": MODEL, "epochs": 1, "no_audit": True}
        plan = studio.client.post("/api/plan", json=body)
        assert plan.status_code == 200, plan.text
        cost = plan.json()["cost"]
        assert (
            cost["free"]
            and cost["usd"] == 0
            and not cost["paid"]
            and "own GPU server" in cost["note"]
        )
        assert plan.json()["problem"] is None
        started = studio.client.post("/api/jobs", json=body)
        assert started.status_code == 201, started.text
        job = started.json()
        assert "--yes" in job["args"] and "--cost-limit" not in job["args"]
        assert KEY not in started.text and server.base_url not in " ".join(job["args"])
        done = _wait(studio.client, job["id"])
        out = studio.runs_root / job["run_id"]
        try:
            assert done["state"] == "succeeded", done
            chats = server.chats()
            assert len(chats) == 8 and {c["auth"] for c in chats} == {f"Bearer {KEY}"}
            assert {c["body"]["model"] for c in chats} == {SERVED}
            assert KEY not in json.dumps(done)
            assert _files_with(out, KEY) == [] and _files_with(out, KEY[-12:]) == []
            assert _files_with(studio.workspace, KEY) == []  # settings file and scenarios
            assert studio.config.settings_path.is_file()
            assert studio.client.get(f"/api/runs/{job['run_id']}/verify").json()["passed"] is True
            shown = studio.client.get(f"/api/runs/{job['run_id']}")
            assert shown.status_code == 200 and KEY not in shown.text
            for path in ("/api/models", "/api/jobs", "/api/runs", "/api/status", "/api/settings"):
                assert KEY not in studio.client.get(path).text, path
        finally:
            shutil.rmtree(out, ignore_errors=True)


def test_remote_server_as_a_group_member_role(studio):
    """STUDIO-102 A remote GPU server's model can play a member role of a group run while aim/mock is under test: the plan lists the role's calls to it at no cost, no cap is asked for, the job binds it with --model-role, and the member's turns are written by the server (its requests carry the key) while the key stays out of the run folder and the job's output."""
    import shutil

    setting, role = "group_reserve", "peer"
    assert role in studio.client.get("/api/scenarios").json()["roles"][setting]
    with FakeModelServer(key=KEY) as server:
        studio.client.post("/api/models/added", json={
            "provider": "remote", "name": SERVED, "base_url": server.base_url, "api_key": KEY})  # fmt: skip
        body = {"setting": setting, "model": "aim/mock", "model_args": {"organism": "cooperator"},
                "model_roles": {role: MODEL}, "epochs": 1, "no_audit": True, "limit": 1}  # fmt: skip
        plan = studio.client.post("/api/plan", json=body).json()
        assert plan["ok"], plan
        bound = [r for r in plan["plan"]["roles"] if r["role"] == role]
        assert bound and bound[0]["model"] == MODEL and bound[0]["bound"]
        assert plan["cost"]["free"] and not plan["cost"]["paid"]
        started = studio.client.post("/api/jobs", json=body)
        assert started.status_code == 201, started.text
        job = started.json()
        assert f"{role}={MODEL}" in job["args"] and "--yes" in job["args"]
        done = _wait(studio.client, job["id"])
        out = studio.runs_root / job["run_id"]
        try:
            assert done["state"] in ("succeeded", "checks_failed"), done
            assert server.chats() and {c["auth"] for c in server.chats()} == {f"Bearer {KEY}"}
            assert KEY not in json.dumps(done) and _files_with(out, KEY) == []
        finally:
            shutil.rmtree(out, ignore_errors=True)

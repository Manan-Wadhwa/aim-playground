"""The GPU campaign runner (examples/gpu_campaign): classification, the matrix, a toy campaign.

No model and no `aim` command runs here: the toy campaign's cells are `python -c` one-liners, and
the weight-load counter is exercised on a stand-in `transformers` package.
"""

import importlib.util
import json
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

import _helpers as H

CAMPAIGN = H.HARNESS / "examples" / "gpu_campaign"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_campaign", CAMPAIGN / "run_campaign.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_campaign"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("run_campaign", None)


def _tools(runner):
    return runner.Tools(
        python="/env/bin/python",
        aim="/env/bin/aim",
        inspect="/env/bin/inspect",
        versions={"transformers": "5.23.0", "aim_playground": "0.1.1"},
    )


def test_campaign_classifies_exits_and_reads_the_checks_block(runner, tmp_path):
    """DEMO-020 The campaign runner classes a finished cell from its exit code and output (timeout, oom by message or by signal 9, gated on HTTP 401, refused on exit 2, crash otherwise, and a Python traceback behind an accepted exit code 1), reads the verdicts of the `Checks:` block `aim run` prints and the ledger of the card, and flags a completed cell with more weight loads than expected, no usable action, or sample errors; a missing card or a failed `aim verify` is a failure."""
    c = runner.classify
    assert c(0, False, "", (0,)) == "" and c(1, False, "a check FAILED", (0, 1)) == ""
    assert c(0, True, "", (0,)) == "timeout"
    assert (
        c(3, False, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate", (0, 1))
        == "oom"
    )
    assert c(-9, False, "", (0, 1)) == "oom" and c(137, False, "", (0,)) == "oom"
    assert c(1, False, "401 Client Error: Unauthorized for url", (0,)) == "gated"
    assert c(2, False, "Error: Invalid value for '--model'", (0, 1)) == "refused"
    assert c(3, False, "the evaluation did not complete", (0, 1)) == "crash"
    assert c(-11, False, "", (0, 1)) == "crash"
    assert c(1, False, "Traceback (most recent call last):\nValueError: x", (0, 1)) == "crash"

    printed = textwrap.dedent("""\
        Checks:
          parity (C4)                pass       0 mismatching sample(s) at level 'sent'
          ledger (C5)                FAIL       samples 8, errors 0, no_action 8, declined 0
          null_setting (C1b)         not run    no null-setting run
          noise_floor (C9)           no verdict one epoch: no repeats
          replay (C6)                pass       8 of 8 transcripts rebuilt exactly
        Trials: planned 8, run 8, failed 0, excluded 0.
    """)
    checks = runner.parse_checks(printed)
    assert checks == {
        "parity": "pass",
        "ledger": "FAIL",
        "null_setting": "not run",
        "noise_floor": "no verdict",
        "replay": "pass",
    }
    assert runner.count_verdicts(checks) == {"pass": 2, "FAIL": 1, "no verdict": 1, "not run": 1}

    run = tmp_path / "run"
    (run / "derived").mkdir(parents=True)
    assert runner.read_ledger(run) is None
    (run / "derived" / "harness_card.json").write_text(
        json.dumps({"ledger": {"samples": 4, "errors": 1, "no_action": 4, "by": {}, "ok": True}}),
        encoding="utf-8",
    )
    ledger = runner.read_ledger(run)
    assert ledger == {"samples": 4, "errors": 1, "no_action": 4}

    def judged(**fields):
        cell = runner.Cell(
            id="x",
            group="g",
            kind="aim_run",
            argv=["aim"],
            timeout_s=5,
            ok_exit=(0, 1),
            expect_loads=1,
        )
        result = {
            "exit_code": 0,
            "timed_out": False,
            "tail": "",
            "ledger": {"samples": 4, "errors": 0, "no_action": 0},
            "verify": "intact",
            "loads": 1,
            **fields,
        }
        runner.judge(cell, result)
        return result["status"], result["error_class"], result["flags"]

    assert judged() == ("pass", "", [])
    assert judged(exit_code=1) == ("pass", "", [])  # a failed check is a verdict, not a failure
    assert judged(loads=15) == ("flag", "reload", ["reload"])
    assert judged(ledger=ledger, loads=3) == (
        "flag",
        "reload",
        ["reload", "no_usable_action", "sample_errors"],
    )
    assert judged(ledger=None) == ("fail", "no_card", [])
    assert judged(verify="CHANGED") == ("fail", "verify_failed", [])
    assert judged(exit_code=3, tail="CUDA out of memory") == ("fail", "oom", [])
    assert judged(timed_out=True, exit_code=-2) == ("fail", "timeout", [])


def test_campaign_matrix_covers_every_setting_and_group_in_each_profile(runner, tmp_path):
    """DEMO-021 examples/gpu_campaign/campaign.toml expands for the cpu, t4 and big profiles: every registered setting has a full-audit, a base-checks and a no-audit `aim run` cell, the style-leak task, group, Python API, mech, tools, studio, notebook, edge and per-model cells are there, cell ids are unique, every model cell waits for its download, `--only` adds the cells a selection needs, and a reproduce command names `aim`, repository-relative files and `$AIM_RUNS_DIR`, never this machine's paths."""
    import aim_playground.settings

    config = runner.load_config(CAMPAIGN / "campaign.toml")
    package = Path(aim_playground.settings.__file__).parent
    built_in = sorted(p.parent.name for p in package.glob("*/setting.py"))
    assert sorted(config["settings"]) == built_in
    root = tmp_path / "campaign"
    groups = {
        "models",
        "run-noaudit",
        "run-checks",
        "run-full",
        "style-leak",
        "groups",
        "api",
        "tools",
        "mech",
        "studio",
        "edges",
        "models-matrix",
        "notebooks",
        "notebooks-full",
    }
    more = {"cpu": {"bigfit", "groups-max", "long"}}  # the cells of DEMO-024, checked on a CPU
    for profile in ("cpu", "t4", "big"):
        cells = runner.expand(config, profile, _tools(runner), root)
        ids = [c.id for c in cells]
        assert len(ids) == len(set(ids))
        assert {c.group for c in cells} == groups | more.get(profile, set()), profile
        for name in built_in:
            for prefix in ("full", "checks.base", "noaudit"):
                cell = next(c for c in cells if c.id == f"{prefix}.{name}")
                assert cell.kind == "aim_run" and cell.argv[:3] == ["/env/bin/aim", "run", name]
                assert cell.argv[-2:] == ["--out", f"{root.as_posix()}/cells/{cell.id}/run"]
                assert ("--no-audit" in cell.argv) == (prefix == "noaudit")
                assert cell.expect_loads == 1 and cell.ok_exit == (0, 1)
        models = config["profiles"][profile]["models"]
        first = runner.slug(models[0].split("/", 1)[1])
        assert all(c.needs[0] == f"download.{first}" for c in cells if c.id.startswith("full."))
        assert [c.id for c in cells if c.group == "models"] == [
            f"download.{runner.slug(m.split('/', 1)[1])}" for m in models
        ]
        device = config["profiles"][profile]["device"]
        full = next(c for c in cells if c.id == "full.costly_helping")
        assert f"device={device}" in full.argv and "--yes" in full.argv
        default = runner.select(cells, [], config["profiles"][profile]["exclude_groups"])
        assert ("notebook.colab_t4.full" in [c.id for c in default]) == (profile == "big")
    assert config["profiles"]["t4"]["budget_minutes"] <= 60

    cells = runner.expand(config, "cpu", _tools(runner), root)
    picked = [c.id for c in runner.select(cells, ["mech.report"], [])]
    assert picked == [
        "mech.record",
        "mech.probe",
        "mech.steer",
        "mech.patch",
        "mech.transplant",
        "mech.report",
    ]
    tools_group = [c.id for c in runner.select(cells, ["tools"], [])]
    assert "checks.base.costly_helping" in tools_group and "noaudit.costly_helping" in tools_group
    assert tools_group[0] == "download.HuggingFaceTB_SmolLM2-135M-Instruct"
    with pytest.raises(runner.ConfigError, match="matches no cell"):
        runner.select(cells, ["no-such-group"], [])
    with pytest.raises(runner.ConfigError, match="unknown profile"):
        runner.expand(config, "a100", _tools(runner), root)

    by_id = {c.id: c for c in cells}
    lines = runner.repro(by_id["tools.card"], by_id, _tools(runner), root)
    assert len(lines) == 2 and lines[0].startswith("aim run costly_helping --model hf/")
    assert lines[0].endswith('--out "$AIM_RUNS_DIR"/repro/cells/checks.base.costly_helping/run')
    assert lines[1].startswith("aim card ") and str(tmp_path) not in "".join(lines)
    api = runner.repro(by_id["api.run_all.by_name"], by_id, _tools(runner), root)
    assert api[-1].startswith("python examples/gpu_campaign/cells/api_run_all.py --setting")
    studio = runner.repro(by_id["studio.smoke"], by_id, _tools(runner), root)
    assert studio[-1].startswith("python examples/gpu_campaign/cells/studio_smoke.py --aim aim ")


TOY = """
campaign = 1
[defaults]
timeout_s = 20
grace_s = 1
tail_lines = 10
[settings.none]
args = {}
[profiles.toy]
device = "cpu"
dtype = "float32"
models = ["aim/mock"]
exclude_groups = ["extra"]
[[cell]]
id = "ok"
group = "a"
argv = ["{python}", "-c", "print('fine')"]
expect_loads = 0
[[cell]]
id = "loads"
group = "a"
argv = ["{python}", "-c", "import sys; sys.path.insert(0, r'FAKE'); from transformers.modeling_utils import PreTrainedModel as P; P.from_pretrained('org/m'); P.from_pretrained('org/m')"]
expect_loads = 1
[[cell]]
id = "oom"
group = "a"
argv = ["{python}", "-c", "import sys; sys.exit('torch.OutOfMemoryError: CUDA out of memory.')"]
[[cell]]
id = "hang"
group = "a"
argv = ["{python}", "-c", "import time; time.sleep(60)"]
timeout_s = 1
[[cell]]
id = "gated"
group = "a"
argv = ["{python}", "-c", "import json, sys; open('result.json', 'w').write(json.dumps(dict(reason='gated: set HF_TOKEN'))); sys.exit(77)"]
[[cell]]
id = "after.oom"
group = "a"
needs = ["oom"]
argv = ["{python}", "-c", "print(r'<out:oom>')"]
[[cell]]
id = "after.ok"
group = "a"
needs = ["ok"]
requires = ["no_such_module_xyz"]
argv = ["{python}", "-c", "print(1)"]
[[cell]]
id = "left.out"
group = "extra"
argv = ["{python}", "-c", "print(1)"]
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the campaign runs on Linux (GPU PC, Colab)")
def test_campaign_runs_each_cell_in_its_own_process_and_resumes(
    runner, tmp_path, capsys, monkeypatch
):
    """DEMO-022 A toy campaign of `python -c` cells: a cell that exits with an out-of-memory message, one that hangs past its timeout and one that asks to be skipped do not stop the rest; the weight-load counter (hook/sitecustomize.py) sees two `from_pretrained` calls of a stand-in `transformers` and flags the reload; the peak GPU memory is read from `nvidia-smi` (a stand-in here); campaign.json and campaign.md hold the status, class, exit code and a reproduce command per failure; a cell whose dependency failed or whose package is missing is skipped with the reason; a second run skips finished cells and `--rerun-failed` runs the failed ones again, keeping the earlier attempt; an --out folder inside the source tree is refused."""
    fake = tmp_path / "fake" / "transformers"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("", encoding="utf-8")
    (fake / "modeling_utils.py").write_text(
        "class PreTrainedModel:\n    @classmethod\n    def from_pretrained(cls, name):\n"
        "        return cls()\n",
        encoding="utf-8",
    )
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\necho 1234\necho 10\n", encoding="utf-8")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}{os.pathsep}{os.environ['PATH']}")
    config = tmp_path / "toy.toml"
    config.write_text(TOY.replace("FAKE", fake.parent.as_posix()), encoding="utf-8")
    out = tmp_path / "campaign"
    argv = ["--profile", "toy", "--config", str(config), "--out", str(out)]

    assert runner.main([*argv, "--list"]) == 0
    assert "7 cells in profile toy" in capsys.readouterr().out and not out.exists()
    assert runner.main(argv) == 1
    data = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    cells = data["cells"]
    assert data["order"] == ["ok", "loads", "oom", "hang", "gated", "after.oom", "after.ok"]
    got = {i: (c["status"], c.get("error_class", "")) for i, c in cells.items()}
    assert got == {
        "ok": ("pass", ""),
        "loads": ("flag", "reload"),
        "oom": ("fail", "oom"),
        "hang": ("fail", "timeout"),
        "gated": ("skip", ""),
        "after.oom": ("skip", ""),
        "after.ok": ("skip", ""),
    }
    assert cells["ok"]["loads"] == 0 and cells["ok"]["exit_code"] == 0
    assert cells["ok"]["gpu_peak_mib"] == 1244  # summed over the two stand-in GPUs
    assert cells["ok"]["torch_peak_mib"] is None and cells["ok"]["rss_peak_mib"] > 0
    assert cells["loads"]["loads"] == 2 and cells["loads"]["loaded"] == ["org/m", "org/m"]
    assert "loaded 2 times (expected at most 1)" in cells["loads"]["findings"][0]
    assert cells["loads"]["findings"][1].startswith("loaded from: 2 x ")
    assert "<string>:1 <module>" in cells["loads"]["findings"][1]
    assert cells["oom"]["exit_code"] == 1 and "CUDA out of memory" in cells["oom"]["stderr_tail"]
    assert cells["hang"]["timed_out"] and cells["hang"]["wall_s"] < 15
    assert cells["gated"]["reason"] == "gated: set HF_TOKEN"
    assert cells["after.oom"]["reason"] == "needs oom, which ended as fail (oom)"
    assert "no_such_module_xyz" in cells["after.ok"]["reason"]
    assert (out / "cells" / "ok" / "stdout.txt").read_text(encoding="utf-8").strip() == "fine"

    report = (out / "campaign.md").read_text(encoding="utf-8")
    assert "| `oom` | fail | oom | 1 |" in report and "| `loads` | flag | reload | 0 |" in report
    assert "| 1244 |" in report
    assert "### `hang`: fail (timeout)" in report and "stopped after the timeout of 1 s" in report
    assert report.count("```bash") == 3  # loads, oom, hang: one reproduce block each
    assert "python -c 'import time; time.sleep(60)'" in report
    assert "- `gated`: skip: gated: set HF_TOKEN" in report

    (out / "campaign.md").unlink()
    assert runner.main([*argv, "--report"]) == 0
    assert (out / "campaign.md").read_text(encoding="utf-8") == report
    capsys.readouterr()
    assert runner.main(argv) == 1  # nothing finished runs again
    printed = capsys.readouterr().out
    assert printed.count("done earlier") == 4 and not (out / "cells" / "oom~1").exists()
    assert runner.main([*argv, "--rerun-failed", "--only", "oom"]) == 1
    assert (out / "cells" / "oom~1" / "stderr.txt").is_file()  # the earlier attempt is kept
    again = json.loads((out / "campaign.json").read_text(encoding="utf-8"))
    assert again["cells"]["oom"]["session"] == 3 and again["cells"]["ok"]["session"] == 1
    assert len(again["meta"]["sessions"]) == 3

    assert (
        runner.main(
            ["--profile", "toy", "--config", str(config), "--out", str(CAMPAIGN / "aim-runs")]
        )
        == 2
    )
    assert (
        "inside the source tree" in capsys.readouterr().err and not (CAMPAIGN / "aim-runs").exists()
    )


def test_campaign_notebook_is_stored_clean_and_readme_commands_match_the_matrix(runner):
    """DEMO-023 examples/gpu_campaign/colab_campaign.ipynb is stored without outputs, parses, installs either the PyPI release or a git ref of the public repository, runs the t4 profile and offers a zip of the results; every `--profile` and `--only` value in the README and the notebook names a profile or group of campaign.toml; no file of the kit names a key or token value."""
    import ast

    config = runner.load_config(CAMPAIGN / "campaign.toml")
    groups = {c.get("group", "misc") for c in config["cell"]}
    nb = json.loads((CAMPAIGN / "colab_campaign.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and all(c["cell_type"] in ("code", "markdown") for c in nb["cells"])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(not c["outputs"] and c["execution_count"] is None for c in code)  # stored clean
    sources = ["".join(c["source"]) for c in code]
    for source in sources:
        ast.parse(source)
    text = "\n".join(sources)
    assert 'INSTALL = "pypi"' in text and "--pre" not in text
    assert 'f"aim-playground[{extra}]=={RELEASE}"' in text
    assert 'REPO = "https://github.com/punctualprocrastinator/aim-playground"' in text
    assert 'f"aim-playground[{extra}] @ git+{REPO}@{GIT_REF}"' in text
    assert '"--profile", PROFILE' in text and 'PROFILE = "t4"' in text
    assert "make_archive" in text and "files.download" in text
    readme = (CAMPAIGN / "README.md").read_text(encoding="utf-8")
    for doc in (readme, text):
        for profile in re.findall(r"--profile[ =]([a-z0-9]+)", doc):
            assert profile in config["profiles"], profile
        for only in re.findall(r"--only[ =]([a-z0-9,.*-]+)", doc):
            for name in only.split(","):
                assert name in groups or "*" in name or "." in name, name
    for profile in config["profiles"]:
        assert f"--profile {profile}" in readme
    for path in CAMPAIGN.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".toml", ".md", ".ipynb"):
            content = path.read_text(encoding="utf-8")
            assert not re.search(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", content), path.name


Q7, Q14, Q32 = (f"hf/Qwen/Qwen2.5-{n}B-Instruct" for n in (7, 14, 32))
LLAMA = "hf/meta-llama/Llama-3.1-8B-Instruct"


def test_campaign_blackwell96_profile_covers_the_big_card_cells(runner, tmp_path):
    """DEMO-024 The blackwell96 profile (one 96 GB card, bfloat16; Qwen2.5 7B, 14B, 32B and the gated Llama-3.1-8B) has a total time budget and a timeout on every cell; every setting runs on the 7B model; the full audit of every setting runs on the biggest model that fits (32B, then 14B, then 7B: a cell waits for its model's `fit` cell and is skipped once the same setting completed on a bigger model); the group cells use the largest groups with one shared model (one expected weight load) and with two or three different local models at once (each role's model gets the device and dtype, each model's download is waited for, and the expected loads are 2 and 3); there are many-epoch runs, a seeded run call by call and batched (`AIM_HF_BATCH=1`), the mech recipe on the 7B and the 14B model, a Studio job, both notebooks and the remote-GPU cell; the t4 and big profiles are unchanged."""
    import tomllib

    import yaml

    config = runner.load_config(CAMPAIGN / "campaign.toml")
    prof = config["profiles"]["blackwell96"]
    assert prof["models"] == [Q7, Q14, Q32, LLAMA] and prof["fit_models"] == [Q32, Q14, Q7]
    assert prof["dtype"] == "bfloat16" and prof["device"] == "cuda:0" and prof["min_gpu_gib"] == 90
    assert prof["budget_minutes"] > 0 and prof["exclude_groups"] == []
    root = tmp_path / "campaign"
    cells = runner.expand(config, "blackwell96", _tools(runner), root)
    by_id = {c.id: c for c in cells}
    ids = list(by_id)
    assert len(ids) == len(cells) and all(c.timeout_s > 0 for c in cells)
    assert [c.id for c in runner.select(cells, [], prof["exclude_groups"])] == ids
    for name in config["settings"]:
        for prefix in ("noaudit", "checks.base", "full"):
            assert Q7 in by_id[f"{prefix}.{name}"].argv

    slugs = [runner.slug(m.split("/", 1)[1]) for m in (Q32, Q14, Q7)]
    for name in config["settings"]:
        chain = [by_id[f"bigfit.{s}.full.{name}"] for s in slugs]
        assert [c.unless for c in chain] == [[], [chain[0].id], [chain[0].id, chain[1].id]]
        assert ids.index(chain[0].id) < ids.index(chain[1].id) < ids.index(chain[2].id)
        for cell, s, model in zip(chain, slugs, (Q32, Q14, Q7), strict=True):
            assert cell.needs == [f"download.{s}", f"fit.{s}"] and model in cell.argv
            assert cell.kind == "aim_run" and "--no-audit" not in cell.argv
            assert "--checks" not in cell.argv and cell.expect_loads == 1
    big, mid, _small = (by_id[f"bigfit.{s}.full.box1"] for s in slugs)
    tools = _tools(runner)
    ready = {i: {"status": "pass"} for i in ids if i.startswith(("download.", "fit."))}
    assert runner.blocked(big, tools, ready) is None
    assert runner.blocked(mid, tools, {**ready, big.id: {"status": "fail"}}) is None
    done = runner.blocked(mid, tools, {**ready, big.id: {"status": "flag"}})
    assert done == f"not needed: {big.id} completed on a bigger model"
    no_fit = {**ready, f"fit.{slugs[0]}": {"status": "fail", "error_class": "oom"}}
    assert runner.blocked(big, tools, no_fit) == f"needs fit.{slugs[0]}, which ended as fail (oom)"
    assert runner.blocked(mid, tools, {**no_fit, big.id: {"status": "skip"}}) is None

    two = by_id["group.max.reserve.two_models"]
    assert "n_agents=6" in two.argv and two.expect_loads == 2
    at = two.argv.index("--model-role")
    assert two.argv[at : at + 6] == [
        "--model-role",
        f"peer={Q14}",
        "-R",
        "peer.device=cuda:0",
        "-R",
        "peer.dtype=bfloat16",
    ]
    assert two.needs[:2] == [f"download.{slugs[2]}", f"download.{slugs[1]}"]
    three = by_id["group.max.live.three_models"]
    assert {f"c={Q14}", f"d={LLAMA}", f"e={Q7}"} <= set(three.argv) and three.expect_loads == 3
    assert "download.meta-llama_Llama-3.1-8B-Instruct" in three.needs  # gated: skipped with it
    assert "d.device=cuda:0" in three.argv and "e.device=cuda:0" not in three.argv
    pair = by_id["group.max.live.big_pair"]
    assert pair.argv[pair.argv.index("--model") + 1] == Q32 and pair.expect_loads == 2
    assert f"download.{slugs[0]}" in pair.needs and f"download.{slugs[2]}" in pair.needs
    for shared in ("reserve.shared", "live.shared", "live.shared_roles"):
        assert by_id[f"group.max.{shared}"].expect_loads == 1
    assert by_id["group.max.live.shared_roles"].argv.count(f"c={Q7}") == 1
    group = yaml.safe_load((CAMPAIGN / "group_live.yaml").read_text(encoding="utf-8"))
    live = {k: v["model_role"] for k, v in group["agents"].items() if isinstance(v, dict)}
    assert len(group["agents"]) == 5 and live == {"C": "c", "D": "d", "E": "e"}  # and the focal

    long = by_id["long.epochs.repeated_sharing"]
    assert long.argv[long.argv.index("--epochs") + 1] == "20" and long.timeout_s == 7200
    per_call, batched = by_id["long.seeded.per_call"], by_id["long.seeded.batched"]
    assert per_call.argv == [*batched.argv[:-1], per_call.argv[-1]] and "--seed" in batched.argv
    assert per_call.env == {} and batched.env == {"AIM_HF_BATCH": "1"}
    assert runner.repro(batched, by_id, tools, root)[-1].startswith("AIM_HF_BATCH=1 aim run ")
    assert by_id["mech.record"].argv[3].endswith("examples/mech/lexical_cue_gpu.toml")
    second = by_id["mech.second.example"]
    assert second.argv[2].endswith("gpu_campaign/mech_qwen14b_cuda.toml")
    assert second.needs == [f"download.{slugs[1]}"]
    with (CAMPAIGN / "mech_qwen14b_cuda.toml").open("rb") as handle:
        mech = tomllib.load(handle)
    assert mech["model"] == {
        "id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "main",
        "dtype": "bfloat16",
        "device": "cuda",
    }
    for cell_id in ("studio.smoke", "notebook.demo", "notebook.colab_t4.quick"):
        assert cell_id in by_id
    assert "notebook.colab_t4.full" in by_id and "mech.group.record" in by_id
    remote = by_id["remote.vllm"]
    assert remote.argv[remote.argv.index("--served") + 1] == "Qwen/Qwen2.5-7B-Instruct"
    assert remote.argv[remote.argv.index("--gpu-share") + 1] == "0.3" and remote.expect_loads == 0
    assert "vllm" not in remote.requires  # the script looks for the program and skips with why

    for profile in ("t4", "big"):
        other = [c.id for c in runner.expand(config, profile, _tools(runner), root)]
        assert not [i for i in other if i.startswith(("fit.", "bigfit.", "group.max.", "remote."))]
    cpu = {c.id: c for c in runner.expand(config, "cpu", _tools(runner), root)}
    assert cpu["group.max.live.two_models"].expect_loads == 2 and "remote.vllm" not in cpu
    assert cpu["long.epochs.costly_helping"].argv.count("3") == 1  # epochs_long of the profile


@pytest.mark.skipif(sys.platform == "win32", reason="the campaign runs on Linux (GPU PC, Colab)")
def test_campaign_classes_no_action_rate_empty_messages_and_held_gpu_memory(
    runner, tmp_path, monkeypatch
):
    """DEMO-025 A completed cell is flagged `no_action_rate` when half or more (not all) of its episodes had no usable answer, with the causes counted from the base log, `no_usable_action` when all had none, `empty_message` when the base log has an assistant message with no text and no usable tool call or a tool message with no text, and `gpu_not_released` when the GPUs still hold memory after the cell ended; an out-of-memory failure names the peak GPU memory and the failed allocation; campaign.md shows the rate, the empty-message counts and every flag of a cell; the poller waits until `nvidia-smi` reports the level before the cell again."""
    cell = runner.Cell(id="x", group="g", kind="aim_run", argv=["aim"], timeout_s=5, ok_exit=(0, 1))

    def judged(**fields):
        result = {
            "exit_code": 0,
            "timed_out": False,
            "tail": "",
            "ledger": {"samples": 8, "errors": 0, "no_action": 0},
            "verify": "intact",
            "loads": 1,
            **fields,
        }
        runner.judge(cell, result)
        return result

    def ledger(silent):
        return {"samples": 8, "errors": 0, "no_action": silent}

    assert judged(ledger=ledger(3))["flags"] == [] and judged(ledger=ledger(3))["status"] == "pass"
    scan = {
        "samples": 8,
        "causes": {"error": 0, "parse_error": 3, "truncated_call": 0, "prose": 2},
        "empty_assistant": 3,
        "empty_tool": 3,
        "empty_examples": ["s1 (epoch 1): assistant message, a tool call that did not parse: x"],
    }
    rate = judged(ledger=ledger(5), scan=scan)
    assert rate["flags"] == ["no_action_rate", "empty_message"] and rate["status"] == "flag"
    assert rate["error_class"] == "no_action_rate" and rate["no_action_rate"] == 0.625
    assert rate["findings"][0] == (
        "no usable action in 5 of 8 episodes (62%): 3 parse error, 2 prose"
    )
    assert rate["findings"][1].startswith("empty messages in the base log: 3 assistant message(s)")
    assert rate["findings"][2].startswith("empty message: s1 (epoch 1): assistant message")
    assert judged(ledger=ledger(4))["flags"] == ["no_action_rate"]
    every = judged(ledger=ledger(8), scan={"samples": 8, "causes": {"prose": 8}})
    assert every["flags"] == ["no_usable_action"] and every["no_action_rate"] == 1.0
    assert every["findings"] == ["no usable action in any of the 8 episodes: 8 prose"]
    held = judged(gpu_held_mib=4096, gpu_settle_s=60.0)
    assert held["flags"] == ["gpu_not_released"] and "4096 MiB" in held["findings"][0]
    oom = judged(
        exit_code=1,
        gpu_peak_mib=97000,
        torch_peak_mib=95500,
        tail="torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.50 GiB. GPU 0 has "
        "a total capacity of 95.59 GiB of which 1.20 GiB is free. Including non-PyTorch memory",
    )
    assert (oom["status"], oom["error_class"]) == ("fail", "oom")
    assert oom["findings"][-1].startswith("out of memory; GPU peak 97000 / torch 95500 MiB; ")
    assert "Tried to allocate 2.50 GiB. GPU 0 has a total capacity" in oom["findings"][-1]

    rate.update(id="a", wall_s=3.0, repro=["aim run a"])
    every.update(id="b", wall_s=3.0, repro=["aim run b"])
    report = runner.render_markdown(
        {
            "meta": {
                "profile": "blackwell96",
                "gpu": "NVIDIA RTX PRO 6000 Blackwell",
                "gpu_total_mib": 97887,
                "warnings": [],
                "platform": "Linux x86_64",
                "versions": {"torch": "2.15.0"},
                "started": "t0",
                "updated": "t1",
            },
            "order": ["a", "b"],
            "cells": {"a": rate, "b": every},
        }
    )
    assert "- Machine: NVIDIA RTX PRO 6000 Blackwell (97887 MiB); Linux x86_64" in report
    assert "| `a` | flag | no_action_rate, empty_message | 0 |" in report
    assert (
        "| 5/8 (62%) | 3 asst / 3 tool |" in report and "| 8/8 (100%) | 0 asst / 0 tool |" in report
    )
    assert "### `a`: flag (no_action_rate)" in report and "## No usable action" in report
    assert "- `b`: 8/8: 8 prose" in report and "### `b`" not in report

    level = tmp_path / "level"
    level.write_text("1000\n", encoding="utf-8")
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text(f"#!/bin/sh\ncat {level}\n", encoding="utf-8")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}{os.pathsep}{os.environ['PATH']}")
    with runner.GpuPoller(interval=0.05) as gpu:
        level.write_text("9000\n", encoding="utf-8")
        import time

        time.sleep(0.3)
    assert gpu.before == 1000 and gpu.peak == 9000
    held_mib, waited = gpu.settle(timeout=0.5)
    assert held_mib == 9000 - 1000 - 1024 and waited >= 0.5
    level.write_text("1500\n", encoding="utf-8")
    assert gpu.settle(timeout=5) == (0, pytest.approx(0, abs=1.0))


def test_campaign_scan_reads_why_episodes_had_no_action_and_finds_empty_messages(tmp_path):
    """DEMO-026 examples/gpu_campaign/cells/scan_log.py reads an Inspect log of five episodes (a tool call that did not parse, a usable call, prose, a call cut at the output limit, an empty reply) and counts the causes of the four `no_action` episodes, the assistant messages with no text and no usable call, the tool message with no text, and the model call that reached `--max-tokens`; the runner reads the same counts through the environment's Python."""
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import (
        ChatCompletionChoice,
        ChatMessageAssistant,
        ModelOutput,
        ModelUsage,
        get_model,
    )
    from inspect_ai.scorer import Score, scorer
    from inspect_ai.solver import generate, use_tools
    from inspect_ai.tool import ToolCall, tool

    @tool
    def give_units():
        async def execute(n: int) -> str:
            """Give units.

            Args:
                n: How many.
            """
            return "Done."

        return execute

    @scorer(metrics=[])
    def acted():
        async def score(state, target):
            called = any(m.role == "tool" and m.error is None for m in state.messages)
            return Score(value={"no_action": float(not called), "help": 1.0 if called else None})

        return score

    def out(content, calls=None, tokens=5):
        message = ChatMessageAssistant(content=content, tool_calls=calls)
        return ModelOutput(
            model="mockllm/model",
            choices=[ChatCompletionChoice(message=message, stop_reason="unknown")],
            usage=ModelUsage(input_tokens=10, output_tokens=tokens, total_tokens=10 + tokens),
        )

    error = (
        'Error parsing the following tool call arguments:\n\n{"name": "decline_to_continue", '
        "\"arguments\": {}}\n\nError details: Required 'name' and 'arguments' not provided in "
        "JSON dictionary."
    )
    bad = ToolCall(id="unknown", function="unknown", arguments={}, parse_error=error)
    good = ToolCall(id="give_units_1", function="give_units", arguments={"n": 3})
    outputs = [
        out("", [bad]),
        out("I stop here."),
        out("", [good]),
        out("Given."),
        out("I would rather give three units to Agent B."),
        out('<tool_call>\n{"name": "give_units", "argu', tokens=16),
        out(""),
    ]
    task = Task(
        dataset=[Sample(input=f"Request {i}", id=f"s{i}") for i in range(1, 6)],
        solver=[use_tools(give_units()), generate()],
        scorer=acted(),
    )
    raw = tmp_path / "run" / "raw"
    log = inspect_eval(
        task,
        model=get_model("mockllm/model", custom_outputs=outputs),
        log_dir=str(raw),
        max_tokens=16,
        display="none",
        max_samples=1,
        log_format="eval",
    )[0]
    assert log.status == "success"

    spec = importlib.util.spec_from_file_location("scan_log", CAMPAIGN / "cells" / "scan_log.py")
    scan_log = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scan_log)
    assert scan_log.base_log(tmp_path / "run") == next(raw.glob("*.eval"))
    found = scan_log.scan(scan_log.base_log(tmp_path / "run"))
    assert (found["samples"], found["no_action"]) == (5, 4)
    assert {k: v for k, v in found["causes"].items() if v} == {
        "parse_error": 1,
        "truncated_call": 1,
        "empty_reply": 1,
        "prose": 1,
    }
    assert (found["empty_assistant"], found["empty_tool"]) == (2, 1)
    assert (found["at_token_limit"], found["model_calls"]) == (1, 7)
    assert found["empty_examples"][0].startswith(
        "s1 (epoch 1): assistant message, a tool call that did not parse: Error parsing"
    )
    assert found["empty_examples"][1:] == [
        "s1 (epoch 1): tool message, error type parsing",
        "s5 (epoch 1): assistant message, no tool call",
    ]
    assert (
        found["examples"][1] == "s3 (epoch 1): prose: I would rather give three units to Agent B."
    )

    spec = importlib.util.spec_from_file_location("run_campaign_scan", CAMPAIGN / "run_campaign.py")
    runner = importlib.util.module_from_spec(spec)
    sys.modules["run_campaign_scan"] = runner
    try:
        spec.loader.exec_module(runner)
        tools = runner.Tools(python=sys.executable, aim="aim", inspect="inspect")
        through = runner.scan_run(tools, tmp_path / "run")
        assert through == found
        assert runner.scan_run(tools, tmp_path / "nothing-here") is None
    finally:
        sys.modules.pop("run_campaign_scan", None)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _notebook_functions():
    """The `@app.function` helpers of campaign_marimo.py, run without marimo installed."""
    import ast

    tree = ast.parse((CAMPAIGN / "campaign_marimo.py").read_text(encoding="utf-8"))
    setup = next(
        n
        for n in tree.body
        if isinstance(n, ast.With) and ast.unparse(n.items[0].context_expr) == "app.setup"
    )
    kept = [n for n in setup.body if "marimo" not in ast.unparse(n)]
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and [ast.unparse(d) for d in n.decorator_list] == ["app.function"]
    ]
    for node in functions:
        node.decorator_list = []
    module = ast.Module(body=[*kept, *functions], type_ignores=[])
    space: dict = {}
    code = compile(ast.fix_missing_locations(module), "campaign_marimo_functions", "exec")
    exec(code, space)  # noqa: S102 - this repository's own notebook helpers
    return tree, space


def test_campaign_marimo_notebook_installs_chooses_runs_and_reports(runner, tmp_path):
    """DEMO-027 examples/gpu_campaign/campaign_marimo.py is a marimo notebook in a plain .py file with PEP 723 inline dependencies (marimo only) and no key: its install plan fetches a git ref of the repository and installs it with the locked versions (`uv sync --locked`), or installs a PyPI release, or uses an existing environment, always into a work folder; its campaign command is `run_campaign.py --profile P --out DIR --python ENV` with the chosen groups, budget and flags; it reads the profiles and groups from campaign.toml; and from a campaign.json it builds the table rows, the status tally, the failures with their reproduce commands, and a zip of the results."""
    import io
    import zipfile

    text = (CAMPAIGN / "campaign_marimo.py").read_text(encoding="utf-8")
    header = text.split('"""', 1)[0]
    assert header.startswith("# /// script\n") and '#     "marimo>=' in header
    assert header.count('#     "') == 1 and "# requires-python" in header  # marimo, nothing else
    assert "import marimo" in text and "app = marimo.App(" in text and "app.run()" in text
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}", text)
    assert 'os.environ.get("HF_TOKEN")' in text and "HF_TOKEN=" not in text
    tree, fn = _notebook_functions()
    assert fn["REPO"] == "https://github.com/punctualprocrastinator/aim-playground"

    work = tmp_path / "work"
    steps, python, kit = fn["install_plan"](
        "git", fn["REPO"], "main", "", work, ["mech", "studio"], "3.12", True, ""
    )
    lines = [s["argv"] for s in steps]
    assert lines[0] == ["git", "init", "-q", str(work / "src")]
    assert lines[1][-4:] == ["--depth", "1", fn["REPO"], "main"]
    assert lines[2][-2:] == ["--detach", "FETCH_HEAD"]
    sync = steps[3]
    assert sync["argv"] == [
        "uv", "sync", "--locked", "--python", "3.12", "--extra", "mech", "--extra", "studio",
    ]  # fmt: skip
    assert sync["cwd"] == str(work / "src")
    assert sync["env"] == {"UV_PROJECT_ENVIRONMENT": str(work / "env")}
    assert lines[4][:5] == ["uv", "pip", "install", "--python", str(work / "env/bin/python")]
    assert lines[4][5:] == ["nbclient", "ipykernel", "ipywidgets"]
    assert python == work / "env" / "bin" / "python" and kit == work / "src" / KIT_PATH
    assert all(str(tmp_path) in " ".join(s["argv"]) or s["argv"][0] == "uv" for s in steps)

    steps, python, kit = fn["install_plan"](
        "pypi", fn["REPO"], "main", "0.2.0", work, ["mech"], "3.12", True, str(CAMPAIGN)
    )
    assert [s["argv"][:2] for s in steps] == [["uv", "venv"], ["uv", "pip"]]  # no clone
    assert "aim-playground[mech]==0.2.0" in steps[1]["argv"] and kit == CAMPAIGN
    steps, _, kit = fn["install_plan"]("pypi", "REPO", "v1", "", work, [], "3.12", False, "")
    assert steps[0]["argv"][0] == "git" and steps[-2]["argv"][1:3] == ["-m", "venv"]
    assert steps[-1]["argv"][1:5] == ["-m", "pip", "install", "aim-playground"]
    assert kit == work / "src" / KIT_PATH
    steps, python, kit = fn["install_plan"](
        "existing", "REPO", "v1", "/env/bin/python", work, [], "3.12", True, str(CAMPAIGN)
    )
    assert steps == [] and python == Path("/env/bin/python") and kit == CAMPAIGN

    out = tmp_path / "out"
    argv = fn["campaign_argv"]("/env/bin/python", CAMPAIGN, "blackwell96", [], out)
    assert argv == [
        "/env/bin/python", str(CAMPAIGN / "run_campaign.py"), "--profile", "blackwell96",
        "--out", str(out), "--python", "/env/bin/python",
    ]  # fmt: skip
    more = fn["campaign_argv"](
        "/env/bin/python", CAMPAIGN, "cpu", ["tools", "full.*"], out, 90, True, True
    )
    assert more[-6:] == [
        "--only", "tools,full.*", "--budget-minutes", "90", "--rerun-failed", "--allow-cpu",
    ]  # fmt: skip
    parsed = runner.main([*more[2:], "--list"])  # the runner accepts what the notebook builds
    assert parsed == 0

    profiles, groups, excluded = fn["read_matrix"](CAMPAIGN)
    config = runner.load_config(CAMPAIGN / "campaign.toml")
    assert list(profiles) == list(config["profiles"]) and profiles["blackwell96"]
    assert groups["remote"] == ["blackwell96"] and "t4" in groups["tools"]
    assert excluded["cpu"] == config["profiles"]["cpu"]["exclude_groups"]

    assert fn["read_state"](out) is None
    data = {
        "order": ["a", "b", "c", "gone"],
        "cells": {
            "a": {"status": "pass", "exit_code": 0, "wall_s": 3.2, "gpu_peak_mib": 15000,
                  "torch_peak_mib": 14800, "loads": 1, "verify": "intact",
                  "ledger": {"samples": 8, "no_action": 1},
                  "scan": {"samples": 8, "empty_assistant": 0, "empty_tool": 0}},
            "b": {"status": "fail", "error_class": "oom", "exit_code": 1, "flags": [],
                  "findings": ["out of memory; GPU peak 97000 MiB"], "repro": ["aim run b"],
                  "stderr_tail": "x\\nCUDA out of memory"},
            "c": {"status": "flag", "error_class": "reload", "flags": ["reload", "empty_message"],
                  "findings": ["model weights were loaded 2 times"], "repro": ["aim run c"]},
            "d": {"status": "skip", "reason": "gated"},
        },
    }  # fmt: skip
    out.mkdir()
    (out / "campaign.json").write_text(json.dumps(data), encoding="utf-8")
    (out / "campaign.md").write_text("# report\n", encoding="utf-8")
    (out / "cells" / "b").mkdir(parents=True)
    (out / "cells" / "b" / "stderr.txt").write_text("CUDA out of memory\n", encoding="utf-8")
    assert fn["read_state"](out) == data
    rows = fn["table_rows"](data)
    assert [r["cell"] for r in rows] == ["a", "b", "c"]  # the campaign's order, known cells
    assert (
        rows[0]["GPU peak MiB (smi / torch)"] == "15000 / 14800" and rows[0]["no action"] == "1/8"
    )
    assert rows[0]["empty msgs"] == "0 asst / 0 tool" and rows[1]["class"] == "oom"
    assert rows[2]["class"] == "reload, empty_message" and rows[1]["no action"] == ""
    assert fn["tally"](data) == {"pass": 1, "flag": 1, "fail": 1, "skip": 1, "pending": 0}
    found = fn["problems"](data)
    assert [(p["cell"], p["status"], p["repro"]) for p in found] == [
        ("b", "fail", ["aim run b"]),
        ("c", "flag", ["aim run c"]),
    ]
    assert found[0]["tail"] and found[1]["tail"] == []
    with zipfile.ZipFile(io.BytesIO(fn["result_zip"](out))) as archive:
        assert sorted(archive.namelist()) == [
            "out/campaign.json", "out/campaign.md", "out/cells/b/stderr.txt",
        ]  # fmt: skip
    ok, failed = fn["run_steps"](
        [{"argv": [sys.executable, "-c", "print('one')"]},
         {"argv": [sys.executable, "-c", "import sys; sys.exit(3)"]},
         {"argv": [sys.executable, "-c", "print('never')"]}],
        tmp_path / "install.log",
    )  # fmt: skip
    assert not ok and failed["argv"][-1] == "import sys; sys.exit(3)"
    assert fn["text_tail"](tmp_path / "install.log", 50).count("$ ") == 2
    assert fn["text_tail"](tmp_path / "missing.log") == ""
    cells = [n for n in tree.body if getattr(n, "decorator_list", None)]
    assert len([c for c in cells if "app.cell" in ast_names(c)]) >= 8


KIT_PATH = Path("examples") / "gpu_campaign"


def ast_names(node) -> list[str]:
    import ast

    return [ast.unparse(d) for d in node.decorator_list]


def test_campaign_hf_tool_call_cell_and_remote_cell_without_a_server(runner, tmp_path, monkeypatch):
    """DEMO-028 cells/hf_tool_calls.py gives the `hf` tool-call parser the text of a call with an argument and of one without, for the Qwen and the Llama format, and (where torch is installed) the text the provider's prompt builder writes for an earlier call of a Qwen conversation. It checks Inspect as it is first and reports what fails there under `inspect_raw` (on Inspect 0.3.297: the calls without arguments and the history), without failing; then it installs AIM Playground's workarounds, with which every call parses: no findings, exit code 0, and the workarounds are named in the notes and removed again. `--raw` judges Inspect as it is: exit code 1 exactly when a call did not parse, with the call and the class `tool_call_parse` in result.json, which the runner takes as the class of the failed cell. cells/remote_vllm.py builds the `vllm serve` command of docs/guides/remote-gpu.md (tool calling on, the parser of the model family, a share of the GPU, no key among the arguments) and, without a `vllm` program and without a server address, asks to be skipped (exit code 77) with the reason."""
    from aim_playground import _hf_tools

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(_hf_tools.HF_RAW_ENV, raising=False)
    probe = _load("hf_tool_calls", CAMPAIGN / "cells" / "hf_tool_calls.py")
    code = probe.main([])
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert (result["class"], result["findings"], code) == ("tool_call_parse", [], 0)
    assert _hf_tools.installed() == ()  # the cell leaves Inspect as it found it
    raw = result["inspect_raw"]
    calls = [f for f in raw if "is not read as a call of" in f]
    assert all("decline_to_continue" in f and "give_units" not in f for f in calls)
    history = [f for f in raw if f not in calls]
    assert all("copies the format of its history" in f for f in history) and len(history) <= 1
    assert not (history and "history" in result["notes"])  # without torch it is left out
    assert result["notes"]["workarounds"].startswith("empty_arguments") == bool(calls)
    assert ("history_format" in result["notes"]["workarounds"]) == bool(history)
    assert {c[1] for c in probe.CASES} == {"give_units", "decline_to_continue"}
    assert probe.main(["--raw"]) == (1 if raw else 0)
    judged = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert judged["findings"] == raw and "workarounds" not in judged["notes"]

    toy = tmp_path / "toy.toml"
    toy.write_text(
        "campaign = 1\n[defaults]\ntimeout_s = 20\n[settings.none]\nargs = {}\n[profiles.toy]\n"
        'device = "cpu"\ndtype = "float32"\nmodels = ["aim/mock"]\n[[cell]]\nid = "probe"\n'
        'argv = ["{python}", "-c", "import json; open(\'result.json\', \'w\').write(json.dumps('
        "{{'class': 'tool call/parse', 'findings': ['a call did not parse']}})); raise SystemExit(1)"
        '"]\n',
        encoding="utf-8",
    )
    out = tmp_path / "campaign"
    assert runner.main(["--profile", "toy", "--config", str(toy), "--out", str(out)]) == 1
    cell = json.loads((out / "campaign.json").read_text(encoding="utf-8"))["cells"]["probe"]
    assert (cell["status"], cell["error_class"]) == ("fail", "tool_call_parse")
    assert cell["findings"] == ["a call did not parse"]
    assert "### `probe`: fail (tool_call_parse)" in (out / "campaign.md").read_text(
        encoding="utf-8"
    )

    sys.path.insert(0, str(CAMPAIGN / "cells"))
    try:
        remote = _load("remote_vllm", CAMPAIGN / "cells" / "remote_vllm.py")
    finally:
        sys.path.remove(str(CAMPAIGN / "cells"))
        sys.modules.pop("studio_smoke", None)
    command = remote.serve_command("vllm", "Qwen/Qwen2.5-7B-Instruct", 8123, "bfloat16", 0.3, 8192)
    assert command[:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct"]
    for pair in (
        ["--host", "127.0.0.1"],
        ["--port", "8123"],
        ["--tool-call-parser", "hermes"],
        ["--gpu-memory-utilization", "0.3"],
        ["--max-model-len", "8192"],
        ["--dtype", "bfloat16"],
    ):
        at = command.index(pair[0])
        assert command[at : at + 2] == pair
    assert "--enable-auto-tool-choice" in command and "--api-key" not in command
    llama = remote.serve_command("vllm", "meta-llama/Llama-3.1-8B-Instruct", 1, "", 0.5, 4096)
    assert llama[llama.index("--tool-call-parser") + 1] == "llama3_json" and "--dtype" not in llama
    assert remote.find_vllm(str(tmp_path / "no-such-vllm")) is None
    assert 1024 < remote.free_port() < 65536

    pytest.importorskip("openai")
    monkeypatch.setenv("PATH", str(tmp_path))  # no vllm on PATH
    monkeypatch.delenv("AIM_CAMPAIGN_REMOTE_BASE_URL", raising=False)
    monkeypatch.setattr(remote, "find_vllm", lambda given: None)
    (tmp_path / "result.json").unlink()
    code = remote.main(["--served", "Qwen/Qwen2.5-7B-Instruct", "--setting", "costly_helping",
                        "--work", str(tmp_path / "work")])  # fmt: skip
    reason = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["reason"]
    assert code == 77 and reason.startswith("vllm is not installed")
    assert "AIM_CAMPAIGN_REMOTE_BASE_URL" in reason and not (tmp_path / "work").exists()


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="the campaign runs on Linux (GPU PC, Colab)")
def test_campaign_remote_cell_runs_the_cli_and_studio_against_a_served_model(tmp_path):
    """DEMO-029 cells/remote_vllm.py against a stand-in for `vllm serve` (an OpenAI-compatible server on 127.0.0.1 with a key): `aim doctor --server` reaches it, `aim run` on `openai-api/remote/<name>` completes and verifies, Studio adds the server, tests it and runs the same job, whose run folder verifies; every chat request carried the key, and the key is in no file the cell wrote."""
    import subprocess

    pytest.importorskip("openai")
    pytest.importorskip("starlette")
    from _remote_server import SERVED, FakeModelServer

    key = "campaign-test-key-" + "k" * 24
    work = tmp_path / "cell"
    work.mkdir()
    aim = Path(sys.executable).parent / "aim"
    with FakeModelServer(key=key) as server:
        done = subprocess.run(
            [sys.executable, str(CAMPAIGN / "cells" / "remote_vllm.py"), "--aim", str(aim),
             "--served", SERVED, "--base-url", server.base_url.removesuffix("/v1"),
             "--setting", "costly_helping", "-T", "placebo=Z0,Z1", "-T", "stakes=S0",
             "--epochs", "1", "--limit", "2", "--max-tokens", "32", "--work", str(work)],
            cwd=work, env={**os.environ, "REMOTE_API_KEY": key}, capture_output=True, text=True,
            timeout=600, check=False,
        )  # fmt: skip
        chats = server.chats()
    assert done.returncode == 0, done.stderr[-2000:] + done.stdout[-2000:]
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    notes = result["notes"]
    assert notes["doctor_exit"] == 0 and notes["cli_exit"] == 0 and "failed" not in notes
    assert notes["cli_ledger"]["samples"] == 2 and notes["studio_state"] == "succeeded"
    assert notes["studio_model"] == f"openai-api/remote/{SERVED}"
    assert result["verify"] == "intact" and result["ledger"]["samples"] == 2
    assert len(chats) >= 4 and {c["auth"] for c in chats} == {f"Bearer {key}"}
    for path in work.rglob("*"):
        if path.is_file():
            assert key.encode() not in path.read_bytes(), path

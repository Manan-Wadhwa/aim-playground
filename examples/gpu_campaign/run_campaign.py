"""Run the GPU campaign: many real `aim` commands on real open models, one fresh process each.

The fast tests use mock models, so they cannot find bugs that only show up on a GPU with real
weights (a model loaded once per audit run, an out-of-memory error, a setting no small model can
answer). This script runs the matrix in `campaign.toml` cell by cell and records what happened.
It needs only the standard library; the programs under test (`aim`, `inspect`, Python) are the
ones next to the Python it is started with (or `--python`).

    python examples/gpu_campaign/run_campaign.py --profile cpu --list
    python examples/gpu_campaign/run_campaign.py --profile cpu --only run-noaudit,tools
    python examples/gpu_campaign/run_campaign.py --profile t4
    python examples/gpu_campaign/run_campaign.py --profile big --out "$AIM_RUNS_DIR/campaign-big"
    python examples/gpu_campaign/run_campaign.py --profile blackwell96 --budget-minutes 600

Every cell runs in its own process group with a timeout, so a crash, a hang or an out-of-memory
kill ends that cell only. Per cell the runner records the command, the exit code, the tail of
stderr and stdout, an error class, the wall time, the peak GPU memory (`nvidia-smi`, polled, and
`torch.cuda.max_memory_allocated` from inside the cell; "n/a" on a CPU), the number of model
weight loads (`hook/sitecustomize.py` counts `from_pretrained` calls), the result of `aim verify`
and the verdict counts of the harness card.

It writes into ``--out`` (default: ``$AIM_RUNS_DIR/<date>-gpu-campaign-<profile>``, else
``./aim-runs/...``; never inside the source tree):

- ``campaign.json``: everything, rewritten after every cell;
- ``campaign.md``: one table row per cell, then the failures with a command to reproduce each;
- ``cells/<id>/``: the cell's run folder, ``stdout.txt``, ``stderr.txt`` and load statistics.

Run it again with the same ``--out`` to continue: finished cells are skipped (`--rerun-failed`
or `--rerun PATTERN` runs some again). Exit code 0: every cell that ran passed; 1: a cell failed
or was flagged; 2: refused before running.

Status of a cell: ``pass``; ``flag`` (it completed, with something to look at: more weight loads
than expected, no usable answer in half or more of the episodes, empty assistant or tool
messages, sample errors, GPU memory still held afterwards); ``fail`` (out of memory, timeout,
crash, refused, a missing or unverifiable run folder); ``skip`` (with the reason: a gated model, a
missing package, a cell it depends on did not complete, the same cell completed on a bigger
model).
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "campaign.toml"
HOOK = HERE / "hook"
SKIP_EXIT = 77
"""Exit code with which a helper cell says "skipped" (the reason is in its result.json)."""
DONE = ("pass", "flag", "fail")
VERDICTS = ("pass", "FAIL", "no verdict", "not run")
PROBED_MODULES = (
    "torch",
    "transformers",
    "accelerate",
    "inspect_ai",
    "aim_playground",
    "transformer_lens",
    "starlette",
    "uvicorn",
    "nbclient",
    "ipykernel",
    "ipywidgets",
    "vllm",
)
REF = re.compile(r"<(out|base_log):([^<>]+)>")
CHECK_LINE = re.compile(
    r"^\s{2}(?P<name>[a-z_]+) \((?P<code>C\d+[a-z]?)\)\s+"
    r"(?P<verdict>pass|FAIL|no verdict|not run)\b"
)

# Error classes, most specific first: (class, pattern over the cell's output).
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "oom",
        re.compile(
            r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED"
            r"|CUDA error: out of memory|\bMemoryError\b|Cannot allocate memory"
            r"|DefaultCPUAllocator: can't allocate",
            re.I,
        ),
    ),
    (
        "gated",
        re.compile(
            r"GatedRepoError|gated repo|401 Client Error|403 Client Error|Access to model \S+ is "
            r"restricted|Invalid username or password|must be authenticated",
            re.I,
        ),
    ),
    (
        "network",
        re.compile(
            r"Temporary failure in name resolution|Max retries exceeded|ConnectionError|"
            r"LocalEntryNotFoundError|couldn't connect to 'https://huggingface.co'|offline mode",
            re.I,
        ),
    ),
)


# --- configuration and matrix expansion ---------------------------------------------------------


@dataclass
class Tools:
    """The programs under test and what the environment has (see `probe`)."""

    python: str
    aim: str
    inspect: str
    versions: dict[str, str | None] = field(default_factory=dict[str, str | None])
    cuda: bool = False
    gpu: str | None = None
    gpu_total_mib: int | None = None

    @property
    def dtype_key(self) -> str:
        """`dtype` from transformers 4.56 on; older versions call it `torch_dtype`."""
        version = self.versions.get("transformers") or ""
        numbers = re.findall(r"\d+", version)[:2]
        return (
            "torch_dtype" if len(numbers) == 2 and tuple(map(int, numbers)) < (4, 56) else "dtype"
        )


@dataclass
class Cell:
    """One command to run, fully expanded."""

    id: str
    group: str
    kind: str
    argv: list[str]
    timeout_s: int
    ok_exit: tuple[int, ...] = (0,)
    expect_loads: int | None = None
    needs: list[str] = field(default_factory=list[str])
    requires: list[str] = field(default_factory=list[str])
    needs_file: str | None = None
    model: str | None = None
    env: dict[str, str] = field(default_factory=dict[str, str])
    unless: list[str] = field(default_factory=list[str])
    """Cells that make this one unnecessary: it is skipped when one of them completed."""


class ConfigError(ValueError):
    """The matrix config is wrong; nothing was run."""


def load_config(path: Path) -> dict[str, Any]:
    """The matrix config (TOML), with the few rules the runner relies on checked."""
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    if config.get("campaign") != 1:
        raise ConfigError(f"{path}: expected `campaign = 1` at the top")
    for key in ("profiles", "settings", "cell"):
        if not config.get(key):
            raise ConfigError(f"{path}: no [{key}] section")
    return config


def slug(text: str) -> str:
    """A name safe in a cell id and a folder name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def _fill(text: str, values: Mapping[str, Any], where: str) -> str:
    try:
        return text.format_map(values)
    except (KeyError, IndexError, ValueError) as error:
        raise ConfigError(f"{where}: cannot fill {text!r}: unknown placeholder {error}") from None


def expand(config: Mapping[str, Any], profile: str, tools: Tools, root: Path) -> list[Cell]:
    """Every cell of `profile`, in config order, with its command filled in.

    References to other cells (``<out:ID>``, ``<base_log:ID>``) stay in the command until the cell
    runs. Cells restricted to other profiles are left out.
    """
    profiles = config["profiles"]
    if profile not in profiles:
        raise ConfigError(f"unknown profile {profile!r}; known: {', '.join(profiles)}")
    prof: dict[str, Any] = profiles[profile]
    defaults: dict[str, Any] = config.get("defaults", {})
    models: list[str] = list(prof["models"])
    settings: dict[str, Any] = config["settings"]
    base: dict[str, Any] = {
        **defaults,
        **prof,
        "profile": profile,
        "aim": tools.aim,
        "python": tools.python,
        "inspect": tools.inspect,
        "here": HERE.as_posix(),
        "repo": HERE.parent.parent.as_posix(),
        "dtype_key": tools.dtype_key,
        "aim_version": tools.versions.get("aim_playground") or "",
    }
    cells: list[Cell] = []
    for template in config["cell"]:
        where = f"cell {template.get('id', '?')}"
        if "profiles" in template and profile not in template["profiles"]:
            continue
        loops: list[str] = list(template.get("foreach", []))
        unknown = set(loops) - {"setting", "model", "fit_model", "checks"}
        if unknown:
            raise ConfigError(
                f"{where}: foreach knows setting, model, fit_model and checks, not {unknown}"
            )
        over_models = models[1:] if template.get("skip_first_model") else models
        if "fit_model" in loops:  # the profile's models, biggest first
            over_models = list(prof.get("fit_models", models[:1]))
        axes = {
            "setting": list(settings) if "setting" in loops else [template.get("setting")],
            "model": over_models if {"model", "fit_model"} & set(loops) else models[:1],
            "checks": list(defaults.get("check_subsets", [])) if "checks" in loops else [None],
        }
        for setting in axes["setting"]:
            for checks in axes["checks"]:
                bigger: list[str] = []  # the same cell on the models tried before this one
                for model in axes["model"]:
                    cell = _cell(template, base, setting, model, checks, settings, root, where)
                    if template.get("fallback"):
                        cell.unless = list(bigger)
                        bigger.append(cell.id)
                    cells.append(cell)
    seen: set[str] = set()
    for cell in cells:
        if cell.id in seen:
            raise ConfigError(f"two cells are called {cell.id}")
        seen.add(cell.id)
    for cell in cells:
        for other in cell.needs:
            if other not in seen:
                raise ConfigError(f"cell {cell.id} needs {other}, which is not in this profile")
    return cells


def _cell(
    template: Mapping[str, Any],
    base: Mapping[str, Any],
    setting: str | None,
    model: str,
    checks: str | None,
    settings: Mapping[str, Any],
    root: Path,
    where: str,
) -> Cell:
    values: dict[str, Any] = {
        **base,
        "model": model,
        "model_id": model.split("/", 1)[1] if "/" in model else model,
        "model_slug": slug(model.split("/", 1)[1] if "/" in model else model),
        "setting": setting or "",
        "checks": checks or "",
        "checks_slug": slug(checks or ""),
    }
    # profile values that are themselves templates
    for key in ("mech_config", "mech_config_2", "mech_group_config", "mech_group_peer_config"):
        if isinstance(values.get(key), str):
            values[key] = _fill(values[key], values, where)
    cell_id = _fill(template["id"], values, where)
    cell_dir = root / "cells" / cell_id
    values.update(cell_dir=cell_dir.as_posix(), out=(cell_dir / "run").as_posix())
    targs = settings.get(setting, {}).get("args", {}) if setting else {}
    lists = {
        "@margs": [
            "-M",
            f"device={values['device']}",
            "-M",
            f"{values['dtype_key']}={values['dtype']}",
        ],
        "@targs": [x for k, v in targs.items() for x in ("-T", f"{k}={v}")],
        "@limit": ["--limit", str(values["limit"])] if values.get("limit") else [],
    }
    argv: list[str] = []
    for item in template["argv"]:
        if isinstance(item, str) and item.startswith("@rargs:"):  # a role's model on the device
            role = item.split(":", 1)[1]
            argv += [
                "-R",
                f"{role}.device={values['device']}",
                "-R",
                f"{role}.{values['dtype_key']}={values['dtype']}",
            ]
            continue
        argv += lists[item] if item in lists else [_fill(str(item), values, where)]
    uses_model = any("{model" in str(item) or item == "@margs" for item in template["argv"])
    needs = [_fill(n, values, where) for n in template.get("needs", [])]
    download = f"download.{values['model_slug']}"
    if uses_model and cell_id != download and model.startswith("hf/"):
        needs.insert(0, download)
    for other in values.get("models", []):  # another model of the profile, e.g. {models[1]}
        used = any(a == other or a.endswith("=" + other) for a in argv)
        if used and other != model and other.startswith("hf/"):
            needs.insert(1 if needs[:1] == [download] else 0, _download_id(other))
    expect = template.get("expect_loads")
    kind = str(template.get("kind", "plain"))
    needs_file = template.get("needs_file")
    return Cell(
        id=cell_id,
        group=str(template.get("group", "misc")),
        kind=kind,
        argv=argv,
        timeout_s=int(_fill(str(template.get("timeout_s", values["timeout_s"])), values, where)),
        # `aim run` exits with 1 when a check on the card failed: a verdict, not a failed cell
        ok_exit=tuple(template.get("ok_exit", [0, 1] if kind == "aim_run" else [0])),
        expect_loads=None if expect is None else int(expect),
        needs=needs,
        requires=list(template.get("requires", [])),
        needs_file=_fill(needs_file, values, where) if needs_file else None,
        model=model if uses_model else None,
        env={str(k): _fill(str(v), values, where) for k, v in template.get("env", {}).items()},
    )


def _download_id(model: str) -> str:
    return "download." + slug(model.split("/", 1)[1] if "/" in model else model)


def select(cells: Sequence[Cell], only: Sequence[str], exclude: Sequence[str]) -> list[Cell]:
    """The cells named by `only` (group names or id patterns) and everything they need.

    Without `only`: every cell whose group is not in `exclude`. The order of `cells` is kept.
    """
    by_id = {c.id: c for c in cells}
    if only:
        wanted = {
            c.id for c in cells if any(c.group == o or fnmatch.fnmatchcase(c.id, o) for o in only)
        }
        unmatched = [
            o for o in only if not any(c.group == o or fnmatch.fnmatchcase(c.id, o) for c in cells)
        ]
        if unmatched:
            groups = ", ".join(dict.fromkeys(c.group for c in cells))
            raise ConfigError(f"--only {', '.join(unmatched)} matches no cell; groups: {groups}")
    else:
        wanted = {c.id for c in cells if c.group not in exclude}
    queue = list(wanted)
    while queue:
        for other in by_id[queue.pop()].needs:
            if other not in wanted:
                wanted.add(other)
                queue.append(other)
    return [c for c in cells if c.id in wanted]


# --- classification and result parsing (pure functions; tests/integration covers them) -----------


def classify(exit_code: int | None, timed_out: bool, text: str, ok_exit: Iterable[int]) -> str:
    """The error class of a finished process: "" when it ended with an accepted exit code.

    `text` is the tail of its stderr and stdout. Classes: ``timeout`` (the runner stopped it),
    ``oom`` (an out-of-memory message, or killed by signal 9 without a timeout: the kernel's
    out-of-memory killer), ``gated`` (HTTP 401/403 from the Hub), ``network``, ``refused`` (exit
    code 2: `aim` refused before running), ``crash`` (anything else, and an accepted non-zero exit
    code that comes with a Python traceback: Python itself exits with 1 on an uncaught error;
    with an out-of-memory message it is ``oom``).
    """
    if timed_out:
        return "timeout"
    # an accepted non-zero exit code is still a failure behind a traceback or an OOM message
    crashed = exit_code != 0 and (
        "Traceback (most recent call last)" in text or PATTERNS[0][1].search(text) is not None
    )
    if exit_code is not None and exit_code in tuple(ok_exit) and not crashed:
        return ""
    for name, pattern in PATTERNS:
        if pattern.search(text):
            return name
    if exit_code in (-9, 137):
        return "oom"
    if exit_code == 2:
        return "refused"
    return "crash"


def parse_checks(stdout: str) -> dict[str, str]:
    """Check name -> verdict, from the ``Checks:`` block `aim run` prints."""
    found: dict[str, str] = {}
    for line in stdout.splitlines():
        match = CHECK_LINE.match(line)
        if match:
            found[match["name"]] = match["verdict"]
    return found


def count_verdicts(checks: Mapping[str, str]) -> dict[str, int]:
    """How many checks ended in each verdict."""
    values = list(checks.values())
    return {v: values.count(v) for v in VERDICTS}


def read_ledger(run: Path) -> dict[str, int] | None:
    """samples, errors, no_action... from the run folder's harness card; None without a card."""
    card = run / "derived" / "harness_card.json"
    try:
        ledger = json.loads(card.read_text(encoding="utf-8"))["ledger"]
    except (OSError, ValueError, KeyError):
        return None
    return {k: v for k, v in ledger.items() if isinstance(v, int) and not isinstance(v, bool)}


def read_stats(folder: Path) -> dict[str, Any]:
    """Weight loads and memory peaks over every Python process of a cell (see hook/)."""
    loads: list[str] = []
    callers: dict[str, int] = {}
    cuda: int | None = None
    rss: int | None = None
    processes = 0
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        processes += 1
        program = Path(str((data.get("argv") or ["?"])[0])).name
        for entry in data.get("loads", []):
            loads.append(str(entry.get("model", "?")))
            # innermost frame first; the frames inside Inspect are the same for every load
            stack = list(reversed(entry.get("caller", [])))
            frames = [f for f in stack if "inspect_ai/" not in f] or stack
            where = f"{program}: " + " < ".join(frames[:3]) if frames else program
            callers[where] = callers.get(where, 0) + 1
        if data.get("cuda_peak_bytes") is not None:
            cuda = max(cuda or 0, int(data["cuda_peak_bytes"]))
        if data.get("rss_peak_kb") is not None:
            rss = max(rss or 0, int(data["rss_peak_kb"]))
    return {
        "loads": len(loads),
        "loaded": loads,
        "load_callers": callers,
        "processes": processes,
        "torch_peak_mib": None if cuda is None else round(cuda / 2**20),
        "rss_peak_mib": None if rss is None else round(rss / 1024),
    }


NO_ACTION_FLAG_RATE = 0.5
"""A completed cell is flagged ``no_action_rate`` from this share of episodes without a usable
answer (``no_action_flag_rate`` in [defaults] changes it); every episode: ``no_usable_action``."""


def _causes_text(causes: Mapping[str, int]) -> str:
    """The scan's count per cause as text: "3 prose, 2 truncated call"."""
    return ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in causes.items() if n)


def judge(cell: Cell, result: dict[str, Any], flag_rate: float = NO_ACTION_FLAG_RATE) -> None:
    """Set ``status``, ``error_class`` and ``findings`` of a finished cell's `result`, in place."""
    findings: list[str] = list(result.get("findings", []))
    error = classify(result["exit_code"], result["timed_out"], result["tail"], cell.ok_exit)
    flags: list[str] = []
    if not error:
        if cell.kind == "aim_run" and result.get("ledger") is None:
            error = "no_card"
            findings.append("the command ended normally but wrote no harness card")
        elif result.get("verify") not in (None, "intact", "n/a"):
            error = "verify_failed"
            findings.append(f"aim verify: {result['verify']}")
    if not error:
        ledger = result.get("ledger") or {}
        samples = ledger.get("samples", 0)
        silent = ledger.get("no_action", 0)
        scan: dict[str, Any] = result.get("scan") or {}
        causes = _causes_text(scan.get("causes") or {})
        why = f": {causes}" if causes else ""
        result["no_action_rate"] = round(silent / samples, 3) if samples else None
        if samples and silent >= samples:
            flags.append("no_usable_action")
            findings.append(f"no usable action in any of the {samples} episodes{why}")
        elif samples and silent and silent / samples >= flag_rate:
            flags.append("no_action_rate")
            findings.append(
                f"no usable action in {silent} of {samples} episodes "
                f"({100 * silent / samples:.0f}%){why}"
            )
        if ledger.get("errors", 0):
            flags.append("sample_errors")
            findings.append(f"{ledger['errors']} of {samples} episodes ended in an error")
        empty = {k: scan.get(k, 0) for k in ("empty_assistant", "empty_tool")}
        if any(empty.values()):
            flags.append("empty_message")
            findings.append(
                f"empty messages in the base log: {empty['empty_assistant']} assistant "
                f"message(s) with no text and no tool call, {empty['empty_tool']} tool "
                "message(s) with no text and no error"
            )
            findings += [f"empty message: {x}" for x in scan.get("empty_examples", [])[:3]]
        if result.get("gpu_held_mib"):
            flags.append("gpu_not_released")
            findings.append(
                f"{result['gpu_held_mib']} MiB of GPU memory were still in use "
                f"{result.get('gpu_settle_s', 0):.0f} s after the cell ended"
            )
        loads = result.get("loads")
        if cell.expect_loads is not None and loads is not None and loads > cell.expect_loads:
            flags.insert(0, "reload")
            sites = [f"{n} x {where}" for where, n in (result.get("load_callers") or {}).items()]
            findings[:0] = [
                f"model weights were loaded {loads} times (expected at most {cell.expect_loads})",
                *(f"loaded from: {site}" for site in sites[:4]),
            ]
    elif error == "timeout":
        findings.append(f"stopped after the timeout of {cell.timeout_s} s")
    elif error == "oom":
        peak = _gpu_text(result)
        asked = re.search(r"Tried to allocate[^\n]{0,150}", result["tail"])
        findings.append(
            "out of memory"
            + (f"; GPU peak {peak} MiB" if peak != "n/a" else "")
            + (f"; {asked[0].strip()}" if asked else "")
        )
    result["error_class"] = error or (flags[0] if flags else "")
    result["flags"] = flags
    result["findings"] = findings
    result["status"] = "fail" if error else ("flag" if flags else "pass")


# --- reproduce commands and the report ----------------------------------------------------------


def shell(
    argv: Sequence[str], tools: Tools, root: Path, env: Mapping[str, str] | None = None
) -> str:
    """`argv` as one shell line a person can paste, from the repository root.

    The environment's programs are written as `aim`, `python` and `inspect`, files of this
    repository relative to its root, and the campaign folder as ``$AIM_RUNS_DIR/repro``.
    """
    repo = HERE.parent.parent.as_posix()
    names = {tools.aim: "aim", tools.python: "python", tools.inspect: "inspect"}
    marker = "AIMCAMPAIGNROOT"
    words: list[str] = []
    for item in argv:
        if item in names:  # also as an argument, e.g. `--aim /env/bin/aim`
            words.append(names[item])
            continue
        item = item.replace(root.as_posix(), marker)
        if item.startswith(repo + "/"):
            item = item[len(repo) + 1 :]
        words.append(shlex.quote(item))
    prefix = "".join(f"{k}={shlex.quote(v)} " for k, v in (env or {}).items())
    return (prefix + " ".join(words)).replace(marker, '"$AIM_RUNS_DIR"/repro')


def render_markdown(data: Mapping[str, Any]) -> str:
    """campaign.md: the header, one table row per cell, the failures and flags, the skips."""
    meta = data["meta"]
    cells: dict[str, dict[str, Any]] = data["cells"]
    order: list[str] = [i for i in data.get("order", list(cells)) if i in cells]
    counts = {
        s: sum(1 for i in order if cells[i]["status"] == s)
        for s in ("pass", "flag", "fail", "skip", "pending")
    }
    versions = ", ".join(f"{k} {v}" for k, v in meta["versions"].items() if v)
    lines = [
        f"# GPU campaign: profile `{meta['profile']}`",
        "",
        f"- Machine: {meta['gpu'] or 'no GPU (CPU)'}"
        + (f" ({meta['gpu_total_mib']} MiB)" if meta.get("gpu_total_mib") else "")
        + f"; {meta['platform']}",
        *(f"- Warning: {w}" for w in meta.get("warnings", [])),
        f"- Versions: {versions}",
        f"- Started {meta['started']}; last update {meta['updated']}",
        "- Cells: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n),
        "",
        "Status: `pass`; `flag` = completed with something to look at; `fail`; `skip` (reason "
        "below); `pending` = not run yet (run the same command again to continue). "
        "Checks = pass / FAIL / no verdict / not run on the harness card. "
        "A FAIL of a check is a verdict about the run, not a failure of the tool.",
        "",
        "| cell | status | class | exit | wall s | GPU peak MiB | RAM peak MiB | loads | verify | "
        "checks | no action | empty msgs |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cell_id in order:
        r = cells[cell_id]
        checks = r.get("verdicts")
        ledger = r.get("ledger") or {}
        no_action = f"{ledger['no_action']}/{ledger['samples']}" if "samples" in ledger else "-"
        if r.get("no_action_rate"):
            no_action += f" ({100 * r['no_action_rate']:.0f}%)"
        scan = r.get("scan") or {}
        empty = (
            f"{scan.get('empty_assistant', 0)} asst / {scan.get('empty_tool', 0)} tool"
            if scan.get("samples") is not None
            else "-"
        )
        row = [
            f"`{cell_id}`",
            r["status"],
            ", ".join(r.get("flags") or []) or r.get("error_class") or "-",
            "-" if r.get("exit_code") is None else str(r["exit_code"]),
            "-" if r.get("wall_s") is None else f"{r['wall_s']:.0f}",
            _gpu_text(r) if "wall_s" in r else "-",
            "-" if r.get("rss_peak_mib") is None else str(r["rss_peak_mib"]),
            "-" if r.get("loads") is None else str(r["loads"]),
            r.get("verify") or "-",
            " / ".join(str(checks[v]) for v in VERDICTS) if checks else "-",
            no_action,
            empty,
        ]
        lines.append("| " + " | ".join(row) + " |")
    flagged = [i for i in order if cells[i]["status"] in ("fail", "flag")]
    # a cell whose only flag is "no usable action" is usually the model, not the tool: one line
    quiet = [
        i for i in flagged if cells[i].get("flags") in (["no_usable_action"], ["no_action_rate"])
    ]
    problems = [i for i in flagged if i not in quiet]
    lines += ["", "## Failures and flags", ""]
    if not problems:
        lines += ["None.", ""]
    for cell_id in problems:
        r = cells[cell_id]
        lines += [f"### `{cell_id}`: {r['status']} ({r.get('error_class') or '-'})", ""]
        lines += [f"- {finding}" for finding in r.get("findings", [])]
        lines.append(
            f"- exit code {r.get('exit_code')}, {r.get('wall_s', 0):.0f} s; output in "
            f"`cells/{cell_id}/`"
        )
        tail = [t for t in str(r.get("stderr_tail") or r.get("tail") or "").splitlines() if t][-6:]
        if tail and r["status"] == "fail":
            lines += ["", "```text", *tail, "```"]
        lines += [
            "",
            "Reproduce (from the repository root, in the environment under test):",
            "",
            "```bash",
            *r.get("repro", []),
            "```",
            "",
        ]
    if quiet:
        lines += [
            "## No usable action",
            "",
            f"{len(quiet)} cells completed, but half or more of their episodes had no usable "
            "answer. The causes are counted from the base log: `prose` (text, no call), "
            "`truncated call` and `truncated prose` (the output limit was reached), `unparsed "
            "call` (text that looks like a call the provider did not parse), `parse error`, "
            "`unusable call` (a call the setting does not count), `empty reply`. On a small "
            "model prose is usually the model, not the tool; the reproduce command of each cell "
            "is in campaign.json.",
            "",
        ]
        for cell_id in quiet:
            r = cells[cell_id]
            ledger = r.get("ledger") or {}
            causes = _causes_text((r.get("scan") or {}).get("causes") or {})
            lines.append(
                f"- `{cell_id}`: {ledger.get('no_action')}/{ledger.get('samples')}"
                + (f": {causes}" if causes else "")
            )
        lines.append("")
    skipped = [i for i in order if cells[i]["status"] in ("skip", "pending")]
    if skipped:
        lines += ["## Skipped and pending", ""]
        lines += [f"- `{i}`: {cells[i]['status']}: {cells[i].get('reason', '')}" for i in skipped]
    return "\n".join(lines).rstrip() + "\n"


def _gpu_text(result: Mapping[str, Any]) -> str:
    smi, torch = result.get("gpu_peak_mib"), result.get("torch_peak_mib")
    if smi is None and torch is None:
        return "n/a"
    parts = ([f"{smi}"] if smi is not None else []) + (
        [f"torch {torch}"] if torch is not None else []
    )
    return " / ".join(parts)


# --- running ------------------------------------------------------------------------------------


class GpuPoller:
    """Polls ``nvidia-smi`` for the memory in use, over every GPU, while a cell runs."""

    def __init__(self, interval: float = 1.0) -> None:
        self.program = shutil.which("nvidia-smi")
        self.interval = interval
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def read(self) -> int | None:
        """MiB in use now, summed over the GPUs; None without a working ``nvidia-smi``."""
        if self.program is None:
            return None
        query = [self.program, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        try:
            done = subprocess.run(query, capture_output=True, text=True, timeout=20, check=False)  # noqa: S603
            return sum(int(float(x)) for x in done.stdout.split()) if done.returncode == 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            now = self.read()
            if now is not None:
                self.peak = max(self.peak or 0, now)

    def __enter__(self) -> GpuPoller:
        self.peak = self.read()
        self.before = self.peak
        self._stop.clear()
        if self.program is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        now = self.read()
        if now is not None:
            self.peak = max(self.peak or 0, now)

    def settle(self, timeout: float, slack_mib: int = 1024) -> tuple[int | None, float]:
        """Wait until the GPUs hold no more than before the cell (plus `slack_mib`).

        A cell that ran out of memory, or was killed, frees its memory when its processes are
        gone; the next cell must not start before that. Returns (MiB still held above the
        level before the cell, or None without ``nvidia-smi``; seconds waited).
        """
        started = time.monotonic()
        before = getattr(self, "before", None)
        if self.program is None or before is None:
            return None, 0.0
        while True:
            now = self.read()
            waited = time.monotonic() - started
            if now is None:
                return None, waited
            if now <= before + slack_mib or waited >= timeout:
                return max(0, now - before - slack_mib) or 0, waited
            time.sleep(1.0)


def probe(python: str) -> Tools:
    """Find `aim` and `inspect` next to `python`, and ask it for versions and the GPU."""
    bin_dir = Path(python).parent

    def beside(name: str) -> str:
        for candidate in (bin_dir / name, bin_dir / f"{name}.exe"):
            if candidate.is_file():
                return candidate.as_posix()
        return shutil.which(name) or name

    code = (
        "import importlib.metadata as m, importlib.util as u, json\n"
        f"names = {PROBED_MODULES!r}\n"
        "dist = {'inspect_ai': 'inspect-ai', 'aim_playground': 'aim-playground',"
        " 'transformer_lens': 'transformer-lens'}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try:\n"
        "        out[n] = m.version(dist.get(n, n)) if u.find_spec(n) else None\n"
        "    except Exception:\n"
        "        out[n] = 'installed' if u.find_spec(n) else None\n"
        "cuda, gpu, total = False, None, None\n"
        "if out.get('torch'):\n"
        "    try:\n"
        "        import torch\n"
        "        cuda = bool(torch.cuda.is_available())\n"
        "        gpu = torch.cuda.get_device_name(0) if cuda else None\n"
        "        total = torch.cuda.get_device_properties(0).total_memory >> 20 if cuda else None\n"
        "    except Exception as error:\n"
        "        gpu = 'torch import failed: ' + str(error)[:200]\n"
        "print('PROBE ' + json.dumps({'versions': out, 'cuda': cuda, 'gpu': gpu,"
        " 'gpu_total_mib': total}))\n"
    )
    tools = Tools(python=Path(python).as_posix(), aim=beside("aim"), inspect=beside("inspect"))
    try:
        done = subprocess.run(  # noqa: S603 - this script's own probe code
            [python, "-c", code], capture_output=True, text=True, timeout=300, check=False
        )
        line = next(x for x in done.stdout.splitlines() if x.startswith("PROBE "))
        found = json.loads(line[6:])
    except (OSError, StopIteration, ValueError, subprocess.SubprocessError):
        return tools
    tools.versions, tools.cuda, tools.gpu = found["versions"], found["cuda"], found["gpu"]
    tools.gpu_total_mib = found.get("gpu_total_mib")
    return tools


def resolve_refs(argv: Sequence[str], root: Path) -> list[str]:
    """Replace ``<out:ID>`` and ``<base_log:ID>`` with paths of cells that already ran."""

    def replace(match: re.Match[str]) -> str:
        run = root / "cells" / match[2] / "run"
        if match[1] == "out":
            return run.as_posix()
        try:
            logs = json.loads((run / "run.json").read_text(encoding="utf-8"))["logs"]
            return (run / logs["base"]).as_posix()
        except (OSError, ValueError, KeyError):
            return (run / "raw" / "BASE_LOG_NOT_FOUND.eval").as_posix()

    return [REF.sub(replace, item) for item in argv]


def _tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    kept = [x for x in text.splitlines() if x.strip() and "it/s]" not in x]
    return "\n".join(kept[-lines:])


def _stop_group(proc: subprocess.Popen[bytes], *, kill: bool) -> None:
    """Ctrl-C (or, with `kill`, SIGKILL) to the cell's whole process group."""
    with contextlib.suppress(OSError, ValueError):
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGINT)
        elif kill:  # Windows: no process groups here, the process itself
            proc.kill()
        else:
            proc.terminate()


def run_process(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    grace: float,
    stdout: Path,
    stderr: Path,
) -> tuple[int | None, bool, float]:
    """Run `argv` in its own process group; (exit code, timed out, seconds).

    At the timeout the group gets Ctrl-C (`aim run` then records the run as stopped), and is
    killed `grace` seconds later if it is still there.
    """
    started = time.monotonic()
    timed_out = False
    with stdout.open("wb") as out, stderr.open("wb") as err:
        try:
            proc = subprocess.Popen(  # noqa: S603 - a list of arguments from the matrix config
                list(argv),
                cwd=cwd,
                env=dict(env),
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as error:
            err.write(f"could not start {argv[0]}: {error}\n".encode())
            return 127, False, time.monotonic() - started
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop_group(proc, kill=False)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=grace)
        finally:
            _stop_group(proc, kill=True)
            proc.wait()
    return proc.returncode, timed_out, time.monotonic() - started


def cell_env(stats: Path, extra: Mapping[str, str]) -> dict[str, str]:
    """The cell's environment: this one, plus the load-counting hook and quiet progress bars."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(HOOK), env.get("PYTHONPATH", "")) if x)
    env.update(
        {
            "AIM_CAMPAIGN_STATS_DIR": str(stats),
            "NO_COLOR": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        }
    )
    env.update(extra)
    return env


def fresh_dir(cell_dir: Path) -> None:
    """Make `cell_dir` new; an earlier attempt is kept beside it as ``<id>~1``, ``~2``..."""
    if cell_dir.exists():
        n = 1
        while cell_dir.with_name(f"{cell_dir.name}~{n}").exists():
            n += 1
        cell_dir.rename(cell_dir.with_name(f"{cell_dir.name}~{n}"))
    cell_dir.mkdir(parents=True)


def run_cell(
    cell: Cell, tools: Tools, root: Path, defaults: Mapping[str, Any], timeout: float
) -> dict[str, Any]:
    """Run one cell and everything read from it afterwards; the cell's record."""
    cell_dir = root / "cells" / cell.id
    fresh_dir(cell_dir)
    argv = resolve_refs(cell.argv, root)
    out_path, err_path = cell_dir / "stdout.txt", cell_dir / "stderr.txt"
    stats_dir = cell_dir / "stats"
    with GpuPoller() as gpu:
        code, timed_out, seconds = run_process(
            argv,
            cwd=cell_dir,
            env=cell_env(stats_dir, cell.env),
            timeout=timeout,
            grace=float(defaults.get("grace_s", 30)),
            stdout=out_path,
            stderr=err_path,
        )
    held, settle_s = gpu.settle(float(defaults.get("gpu_settle_s", 60)))
    lines = int(defaults.get("tail_lines", 25))
    stderr_tail, stdout_tail = _tail(err_path, lines), _tail(out_path, lines)
    result: dict[str, Any] = {
        "id": cell.id,
        "group": cell.group,
        "kind": cell.kind,
        "model": cell.model,
        "argv": argv,
        "command": shell(argv, tools, root, cell.env),
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": round(seconds, 1),
        "stderr_tail": stderr_tail,
        "stdout_tail": stdout_tail,
        "tail": f"{stderr_tail}\n{stdout_tail}",
        "gpu_peak_mib": gpu.peak,
        "gpu_before_mib": gpu.before,
        "gpu_held_mib": held,
        "gpu_settle_s": round(settle_s, 1),
        "expect_loads": cell.expect_loads,
        "verify": None,
        "ledger": None,
        "verdicts": None,
        "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    result.update(read_stats(stats_dir))
    run = cell_dir / "run"
    if cell.kind == "aim_run":
        try:
            checks = parse_checks(out_path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            checks = {}
        result["checks"] = checks
        result["verdicts"] = count_verdicts(checks) if checks else None
        result["ledger"] = read_ledger(run)
    if cell.kind in ("aim_run", "sealed") and code in cell.ok_exit and not timed_out:
        result["verify"] = verify(tools, run)
    if cell.kind == "aim_run" and result["ledger"] is not None:
        result["scan"] = scan_run(tools, run)
    extra_path = cell_dir / "result.json"
    helper_class = ""
    if extra_path.is_file():  # a helper cell's own findings
        try:
            extra = json.loads(extra_path.read_text(encoding="utf-8"))
            helper_class = slug(str(extra.get("class", ""))) if isinstance(extra, dict) else ""
            result.update(
                {
                    k: extra[k]
                    for k in ("findings", "verdicts", "ledger", "verify", "notes", "reason", "scan")
                    if k in extra
                }
            )
        except (OSError, ValueError):
            pass
    if code == SKIP_EXIT and not timed_out:
        result.update(
            status="skip",
            error_class="",
            flags=[],
            findings=[],
            reason=result.get("reason") or stdout_tail.splitlines()[-1:] or "skipped",
        )
        if isinstance(result["reason"], list):
            result["reason"] = result["reason"][0]
        return result
    judge(cell, result, float(defaults.get("no_action_flag_rate", NO_ACTION_FLAG_RATE)))
    if result["status"] == "fail" and result["error_class"] == "crash" and helper_class:
        result["error_class"] = helper_class  # the helper cell's own name for what it found
    if result["error_class"] == "gated":
        result.update(
            status="skip",
            reason="the model is gated or needs a login (HTTP 401/403): "
            "accept its licence and set HF_TOKEN",
        )
    return result


def verify(tools: Tools, run: Path) -> str:
    """`aim verify RUN`: "intact", "CHANGED", "not sealed" or "error (exit N)"."""
    try:
        done = subprocess.run(  # noqa: S603 - the environment's own `aim`
            [tools.aim, "verify", str(run)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"error ({type(error).__name__})"
    return {0: "intact", 1: "CHANGED", 2: "not sealed"}.get(
        done.returncode, f"error (exit {done.returncode})"
    )


def scan_run(tools: Tools, run: Path) -> dict[str, Any] | None:
    """What cells/scan_log.py finds in the run's base log, or None when it could not read it.

    The log is read by the environment under test (`.eval` files need Inspect): why episodes
    had no usable answer, and assistant or tool messages that are empty.
    """
    try:
        done = subprocess.run(  # noqa: S603 - this kit's own script, the environment's Python
            [tools.python, str(HERE / "cells" / "scan_log.py"), str(run)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        line = next(x for x in done.stdout.splitlines() if x.startswith("SCAN "))
        found = json.loads(line[5:])
    except (OSError, StopIteration, ValueError, subprocess.SubprocessError):
        return None
    return found if isinstance(found, dict) else None


def blocked(cell: Cell, tools: Tools, cells: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Why `cell` cannot run now (a missing package or file, a cell it needs), or None."""
    for other in cell.unless:
        if cells.get(other, {}).get("status") in ("pass", "flag"):
            return f"not needed: {other} completed on a bigger model"
    missing = [m for m in cell.requires if not tools.versions.get(m)]
    if missing:
        return f"not installed in this environment: {', '.join(missing)}"
    if cell.needs_file and not Path(cell.needs_file).is_file():
        return f"file not found: {cell.needs_file}"
    for other in cell.needs:
        status = cells.get(other, {}).get("status", "pending")
        if status not in ("pass", "flag"):
            why = cells.get(other, {}).get("reason") or cells.get(other, {}).get("error_class")
            return f"needs {other}, which ended as {status}" + (f" ({why})" if why else "")
    return None


def repro(cell: Cell, by_id: Mapping[str, Cell], tools: Tools, root: Path) -> list[str]:
    """The commands that reproduce `cell`: the cells it reads from first, then its own."""
    lines: list[str] = []
    seen: set[str] = set()

    def add(c: Cell) -> None:
        for other in c.needs:
            if other in by_id and other not in seen and not other.startswith("download."):
                seen.add(other)
                add(by_id[other])
        lines.append(shell(resolve_refs(c.argv, root), tools, root, c.env))

    add(cell)
    return lines


def inside_source_tree(path: Path) -> bool:
    """Whether `path` is inside the checkout this script is in (run folders never go there)."""
    repo = HERE.parent.parent
    if not (repo / "pyproject.toml").is_file():
        return False  # the script was copied out of a checkout
    resolved = path.resolve()
    return resolved == repo or repo in resolved.parents


def default_out(profile: str) -> Path:
    """``$AIM_RUNS_DIR/<date>-gpu-campaign-<profile>``, else the same under ``./aim-runs``."""
    base = os.environ.get("AIM_RUNS_DIR")
    root = Path(base) if base else Path.cwd() / "aim-runs"
    return root / f"{time.strftime('%Y-%m-%d')}-gpu-campaign-{profile}"


def save(root: Path, data: Mapping[str, Any]) -> None:
    """Write campaign.json and campaign.md (each replaced in one step)."""
    for name, text in (
        ("campaign.json", json.dumps(data, indent=2) + "\n"),
        ("campaign.md", render_markdown(data)),
    ):
        temp = root / f".{name}.tmp"
        temp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temp, root / name)


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; see the module docstring for the exit codes."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--profile", required=True, help="cpu, t4, big or blackwell96 (see campaign.toml)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="The matrix (TOML).")
    parser.add_argument("--out", type=Path, help="Campaign folder; give the same one to continue.")
    parser.add_argument("--only", help="Comma-separated group names or cell-id patterns (fnmatch).")
    parser.add_argument("--list", action="store_true", help="Print the cells and stop.")
    parser.add_argument(
        "--report", action="store_true", help="Write campaign.md again from campaign.json; stop."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print every command; run nothing.")
    parser.add_argument(
        "--rerun-failed", action="store_true", help="Run failed and flagged cells again."
    )
    parser.add_argument("--rerun", help="Run again the finished cells matching these id patterns.")
    parser.add_argument("--timeout", type=int, help="Seconds per cell (overrides the config).")
    parser.add_argument(
        "--budget-minutes", type=float, help="Start no cell after this many minutes."
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Python of the environment under test."
    )
    parser.add_argument("--allow-cpu", action="store_true", help="Run a GPU profile without a GPU.")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.profile not in config["profiles"]:
            raise ConfigError(
                f"unknown profile {args.profile!r}; known: {', '.join(config['profiles'])}"
            )
        root = (args.out or default_out(args.profile)).resolve()
        if inside_source_tree(root):
            raise ConfigError(
                f"{root} is inside the source tree; set AIM_RUNS_DIR or pass --out "
                "(run folders never go into the repository)"
            )
        tools = probe(args.python)
        profile: dict[str, Any] = config["profiles"][args.profile]
        cells = expand(config, args.profile, tools, root)
        only = [x.strip() for x in (args.only or "").split(",") if x.strip()]
        chosen = select(cells, only, profile.get("exclude_groups", []))
    except (ConfigError, OSError, tomllib.TOMLDecodeError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    by_id = {c.id: c for c in cells}

    if args.report:
        try:
            data = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"REFUSED: no campaign to report in {root}: {error}", file=sys.stderr)
            return 2
        for cell_id, record in data["cells"].items():
            if cell_id in by_id and "repro" in record:  # the commands follow from the matrix
                record["repro"] = repro(by_id[cell_id], by_id, tools, root)
        save(root, data)
        print(f"Wrote {root / 'campaign.md'}")
        return 0
    if args.list or args.dry_run:
        for cell in chosen:
            print(f"{cell.id:44} {cell.group:16} timeout {cell.timeout_s} s")
            if args.dry_run:
                print("    " + shell(cell.argv, tools, root, cell.env))
        print(f"{len(chosen)} cells in profile {args.profile}.")
        return 0

    if not tools.versions.get("aim_playground"):
        print(f"REFUSED: aim-playground is not installed for {tools.python}", file=sys.stderr)
        return 2
    if str(profile["device"]).startswith("cuda") and not tools.cuda and not args.allow_cpu:
        print(
            f"REFUSED: profile {args.profile} needs a CUDA GPU and torch sees none "
            f"({tools.gpu or 'torch.cuda.is_available() is False'}). Use --profile cpu, or "
            "--allow-cpu to record how every cell fails without one.",
            file=sys.stderr,
        )
        return 2

    warnings: list[str] = []
    wanted_gib = float(profile.get("min_gpu_gib", 0))
    if wanted_gib and tools.gpu_total_mib and tools.gpu_total_mib < wanted_gib * 1024:
        warnings.append(
            f"profile {args.profile} is written for a GPU with {wanted_gib:g} GiB; this one has "
            f"{tools.gpu_total_mib / 1024:.0f} GiB, so expect out-of-memory cells"
        )
        print(f"WARNING: {warnings[-1]}", file=sys.stderr)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "campaign.json"
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta = {
        "profile": args.profile,
        "started": now,
        "updated": now,
        "gpu": tools.gpu,
        "gpu_total_mib": tools.gpu_total_mib,
        "warnings": warnings,
        "platform": f"{platform.system()} {platform.machine()}, Python "
        f"{platform.python_version()} (runner)",
        "versions": tools.versions,
        "python": tools.python,
        "config": str(args.config),
        "sessions": [],
    }
    data: dict[str, Any] = {"campaign": 1, "meta": meta, "order": [], "cells": {}}
    if state_path.is_file():
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if data["meta"]["profile"] != args.profile:
            print(
                f"REFUSED: {root} holds a campaign of profile {data['meta']['profile']}; "
                "choose another --out",
                file=sys.stderr,
            )
            return 2
        data["meta"].update(
            versions=tools.versions,
            gpu=tools.gpu,
            python=tools.python,
            gpu_total_mib=tools.gpu_total_mib,
            warnings=warnings,
        )
    data["meta"]["sessions"].append(
        {
            "started": now,
            "versions": tools.versions,
            "argv": list(argv) if argv is not None else sys.argv[1:],
        }
    )
    session = len(data["meta"]["sessions"])
    data["order"] = [c.id for c in cells if c.id in data["cells"] or c in chosen]
    results: dict[str, dict[str, Any]] = data["cells"]
    again = [x.strip() for x in (args.rerun or "").split(",") if x.strip()]
    budget = (
        args.budget_minutes
        if args.budget_minutes is not None
        else float(profile.get("budget_minutes", 0))
    )
    started = time.monotonic()
    data["meta"]["budget_minutes"] = budget
    limit = f", at most {budget:g} min" if budget else ""
    print(f"Campaign {args.profile}: {len(chosen)} cells{limit} -> {root}", flush=True)

    for number, cell in enumerate(chosen, 1):
        old = results.get(cell.id)
        redo = old is not None and (
            (args.rerun_failed and old["status"] in ("fail", "flag"))
            or any(fnmatch.fnmatchcase(cell.id, p) for p in again)
        )
        if old is not None and old["status"] in DONE and not redo:
            print(f"[{number}/{len(chosen)}] {cell.id}: done earlier ({old['status']})", flush=True)
            continue
        reason = blocked(cell, tools, results)
        spent = (time.monotonic() - started) / 60
        timeout = float(args.timeout or cell.timeout_s)
        if reason is not None:
            record: dict[str, Any] = {
                "id": cell.id,
                "group": cell.group,
                "status": "skip",
                "reason": reason,
            }
        elif budget and spent >= budget:
            record = {
                "id": cell.id,
                "group": cell.group,
                "status": "pending",
                "reason": f"the time budget of {budget:g} min was used up; run the same "
                "command again to continue",
            }
        else:
            if budget:
                timeout = min(timeout, max(60.0, (budget - spent) * 60))
            print(f"[{number}/{len(chosen)}] {cell.id} ...", end=" ", flush=True)
            record = run_cell(cell, tools, root, config.get("defaults", {}), timeout)
            record["repro"] = repro(cell, by_id, tools, root)
            extra = f" ({record['error_class']})" if record.get("error_class") else ""
            print(f"{record['status']}{extra} in {record.get('wall_s', 0):.0f} s", flush=True)
        if record["status"] in ("skip", "pending") and "wall_s" not in record:
            print(
                f"[{number}/{len(chosen)}] {cell.id}: {record['status']}: {record['reason']}",
                flush=True,
            )
        record["session"] = session
        results[cell.id] = record
        data["meta"]["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        save(root, data)
    save(root, data)

    tally = {
        s: sum(1 for c in chosen if results[c.id]["status"] == s)
        for s in ("pass", "flag", "fail", "skip", "pending")
    }
    print("Done: " + ", ".join(f"{n} {s}" for s, n in tally.items() if n))
    print(f"Wrote {root / 'campaign.md'} and {root / 'campaign.json'}")
    for cell in chosen:
        r = results[cell.id]
        if r["status"] in ("fail", "flag"):
            print(
                f"  {r['status'].upper()} {cell.id} ({r.get('error_class')}): "
                f"{'; '.join(r.get('findings', [])) or 'see campaign.md'}"
            )
    return 1 if tally["fail"] or tally["flag"] else 0


if __name__ == "__main__":
    sys.exit(main())

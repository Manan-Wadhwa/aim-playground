# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.14",
# ]
# ///
"""The GPU campaign as a marimo notebook, for a fresh Linux machine with one big GPU.

    uvx marimo edit --sandbox campaign_marimo.py      # or: marimo edit / marimo run
    python campaign_marimo.py -- --autorun --profile cpu --only tools --work ~/aim-campaign

It builds the environment under test in its own folder (aim-playground from PyPI, or from a git ref
of the repository), lets you pick a profile and cell groups of campaign.toml,
runs run_campaign.py in a subprocess and shows the progress, the result table and the failures
(with the commands that reproduce them) while it runs. The last cell offers campaign.json,
campaign.md and a zip. No key is in this file: a Hugging Face token is read from the
environment (HF_TOKEN) by the programs that need it. README.md of this folder has the details.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="AIM Playground GPU campaign")

with app.setup:
    import io
    import json
    import os
    import shlex
    import shutil
    import signal
    import subprocess
    import sys
    import tomllib
    import zipfile
    from pathlib import Path

    import marimo as mo

    REPO = "https://github.com/punctualprocrastinator/aim-playground"
    DEFAULT_REF = "main"
    KIT = "examples/gpu_campaign"
    NOTEBOOK_PACKAGES = ["nbclient", "ipykernel", "ipywidgets"]
    STATUSES = ("pass", "flag", "fail", "skip", "pending")


@app.function
def install_plan(source, repo, ref, version, work, extras, python_version, have_uv, kit_here):
    """The commands that build the environment under test.

    `source` is "git" (clone `ref` of `repo` and install it with its locked versions), "pypi"
    (the release `version`, or the newest one when empty) or "existing" (nothing is installed:
    `version` is then the path of a Python that already has aim-playground). The campaign kit is
    taken from the clone, or from `kit_here` (this notebook's folder) when that is given and
    nothing is cloned. Returns (steps, the environment's Python, the kit folder); a step is a
    dict with `title`, `argv`, and optionally `cwd` and `env`.
    """
    work = Path(work).expanduser()
    src, env = work / "src", work / "env"
    python = env / "bin" / "python"
    extras = [e for e in extras if e]
    steps = []
    clone = source == "git" or not kit_here
    if clone:
        steps += [
            {"title": "make the checkout folder", "argv": ["git", "init", "-q", str(src)]},
            {
                "title": f"fetch {ref}",
                "argv": ["git", "-C", str(src), "fetch", "--depth", "1", repo, ref],
            },
            {
                "title": "check it out",
                "argv": ["git", "-C", str(src), "checkout", "-q", "--detach", "FETCH_HEAD"],
            },
        ]
    kit = src / KIT if clone else Path(kit_here)
    if source == "existing":
        return steps, Path(version).expanduser(), kit
    spec = "aim-playground" + (f"[{','.join(extras)}]" if extras else "")
    if source == "git" and have_uv:  # the versions of the repository's lock file
        sync = ["uv", "sync", "--locked", "--python", python_version]
        for extra in extras:
            sync += ["--extra", extra]
        steps.append(
            {
                "title": "install aim-playground with its locked versions (uv sync)",
                "argv": sync,
                "cwd": str(src),
                "env": {"UV_PROJECT_ENVIRONMENT": str(env)},
            }
        )
        target = None
    elif source == "git":
        target = str(src) + (f"[{','.join(extras)}]" if extras else "")
    else:
        target = spec + (f"=={version}" if version else "")
    if have_uv:
        if target is not None:
            steps.append(
                {
                    "title": "make the environment",
                    "argv": ["uv", "venv", "--python", python_version, str(env)],
                }
            )
        packages = ([target] if target is not None else []) + NOTEBOOK_PACKAGES
        steps.append(
            {
                "title": "install " + ", ".join(packages),
                "argv": ["uv", "pip", "install", "--python", str(python), *packages],
            }
        )
    else:
        steps += [
            {"title": "make the environment", "argv": [sys.executable, "-m", "venv", str(env)]},
            {
                "title": f"install {target}",
                "argv": [str(python), "-m", "pip", "install", str(target), *NOTEBOOK_PACKAGES],
            },
        ]
    return steps, python, kit


@app.function
def campaign_argv(
    python, kit, profile, groups, out, budget_minutes=None, rerun_failed=False, allow_cpu=False
):
    """The command line of run_campaign.py for these choices (no `--only`: the profile's set)."""
    argv = [str(python), str(Path(kit) / "run_campaign.py"), "--profile", profile]
    argv += ["--out", str(out), "--python", str(python)]
    if groups:
        argv += ["--only", ",".join(groups)]
    if budget_minutes:
        argv += ["--budget-minutes", f"{float(budget_minutes):g}"]
    if rerun_failed:
        argv.append("--rerun-failed")
    if allow_cpu:
        argv.append("--allow-cpu")
    return argv


@app.function
def read_matrix(kit):
    """Profiles (name -> description) and group names of the kit's campaign.toml."""
    with (Path(kit) / "campaign.toml").open("rb") as handle:
        config = tomllib.load(handle)
    profiles = {name: str(p.get("about", "")) for name, p in config["profiles"].items()}
    groups = {}
    for cell in config["cell"]:
        only = cell.get("profiles")
        groups.setdefault(str(cell.get("group", "misc")), set()).update(only or profiles)
    excluded = {name: list(p.get("exclude_groups", [])) for name, p in config["profiles"].items()}
    return profiles, {g: sorted(p) for g, p in groups.items()}, excluded


@app.function
def read_state(out):
    """campaign.json of the campaign folder `out`, or None when there is none yet."""
    try:
        return json.loads((Path(out) / "campaign.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@app.function
def table_rows(data):
    """One row per cell of a campaign.json, in the campaign's order."""
    rows = []
    cells = data.get("cells", {})
    for cell_id in [i for i in data.get("order", list(cells)) if i in cells]:
        r = cells[cell_id]
        ledger = r.get("ledger") or {}
        scan = r.get("scan") or {}
        gpu = [str(x) for x in (r.get("gpu_peak_mib"), r.get("torch_peak_mib")) if x is not None]
        rows.append(
            {
                "cell": cell_id,
                "status": r.get("status", ""),
                "class": ", ".join(r.get("flags") or []) or r.get("error_class") or "",
                "exit": r.get("exit_code"),
                "wall s": r.get("wall_s"),
                "GPU peak MiB (smi / torch)": " / ".join(gpu) or "n/a",
                "loads": r.get("loads"),
                "verify": r.get("verify") or "",
                "no action": (
                    f"{ledger.get('no_action')}/{ledger.get('samples')}"
                    if "samples" in ledger
                    else ""
                ),
                "empty msgs": (
                    f"{scan.get('empty_assistant', 0)} asst / {scan.get('empty_tool', 0)} tool"
                    if scan.get("samples") is not None
                    else ""
                ),
                "reason": r.get("reason", ""),
            }
        )
    return rows


@app.function
def tally(data):
    """How many cells ended in each status."""
    found = [c.get("status") for c in data.get("cells", {}).values()]
    return {s: found.count(s) for s in STATUSES}


@app.function
def problems(data):
    """The failed and flagged cells: id, status, class, findings, output tail, reproduce lines."""
    out = []
    cells = data.get("cells", {})
    for cell_id in [i for i in data.get("order", list(cells)) if i in cells]:
        r = cells[cell_id]
        if r.get("status") not in ("fail", "flag"):
            continue
        tail = [t for t in str(r.get("stderr_tail") or r.get("tail") or "").splitlines() if t]
        out.append(
            {
                "cell": cell_id,
                "status": r["status"],
                "class": ", ".join(r.get("flags") or []) or r.get("error_class") or "",
                "findings": list(r.get("findings", [])),
                "tail": tail[-8:] if r["status"] == "fail" else [],
                "repro": list(r.get("repro", [])),
            }
        )
    return out


@app.function
def result_zip(out):
    """campaign.json, campaign.md and every cell's stdout.txt and stderr.txt, as zip bytes."""
    out = Path(out)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.glob("campaign.*")) + sorted(out.glob("cells/*/std*.txt")):
            if path.is_file() and path.stat().st_size < 20_000_000:
                archive.write(path, path.relative_to(out.parent).as_posix())
    return buffer.getvalue()


@app.function
def text_tail(path, lines=30):
    """The last `lines` lines of a text file ("" when it is not there)."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


@app.function
def run_steps(steps, log):
    """Run install steps in order, their output appended to `log`; (ok, the failed step or None)."""
    with Path(log).open("a", encoding="utf-8") as handle:
        for step in steps:
            handle.write(f"\n$ {shlex.join(step['argv'])}\n")
            handle.flush()
            try:
                done = subprocess.run(  # noqa: S603 - the install plan shown on the page
                    step["argv"],
                    cwd=step.get("cwd"),
                    env={**os.environ, **step.get("env", {})},
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            except OSError as error:
                handle.write(f"could not start: {error}\n")
                return False, step
            if done.returncode != 0:
                return False, step
    return True, None


@app.cell
def _():
    mo.md("""
    # AIM Playground: GPU campaign

    This notebook runs the bug-hunt campaign of `examples/gpu_campaign` on this machine:
    many real `aim` commands on open models, each in its own process with a timeout. It
    tests the tool. Nothing it writes is evidence about how AI systems behave.

    1. **Install** aim-playground into its own environment (below).
    2. **Choose** a profile and cell groups.
    3. **Run**, and watch the table fill. Failures come with the command that reproduces them.
    4. **Download** `campaign.json` and `campaign.md`.

    Run folders and model weights are written under the work folder and the Hugging Face
    cache, never into a repository. No key is stored here: for the gated Llama model, set
    `HF_TOKEN` in the environment before you start marimo.
    """)


@app.cell
def _():
    args = mo.cli_args()
    script_mode = mo.app_meta().mode == "script"
    autorun = script_mode and "autorun" in args
    here = Path(__file__).resolve().parent
    kit_here = str(here) if (here / "run_campaign.py").is_file() else ""
    state = {"proc": None, "out": None, "log": None}  # the running campaign, kept across reruns
    return args, autorun, kit_here, script_mode, state


@app.cell
def _(args, kit_here):
    source = mo.ui.radio(
        options={
            "a git ref of the repository": "git",
            "a release from PyPI": "pypi",
            "an environment that already exists": "existing",
        },
        value={
            "git": "a git ref of the repository",
            "pypi": "a release from PyPI",
            "existing": "an environment that already exists",
        }[str(args.get("source") or "pypi")],
        label="Install aim-playground from",
    )
    repo = mo.ui.text(value=str(args.get("repo") or REPO), label="Repository", full_width=True)
    ref = mo.ui.text(
        value=str(args.get("ref") or DEFAULT_REF), label="Git ref (branch, tag, commit)"
    )
    version = mo.ui.text(
        value=str(args.get("version") or args.get("python") or ""),
        label="PyPI version (empty: newest), or the existing environment's Python",
        full_width=True,
    )
    work = mo.ui.text(
        value=str(args.get("work") or "~/aim-campaign"), label="Work folder", full_width=True
    )
    extras = mo.ui.multiselect(
        options=["mech", "studio", "openai"],
        value=["mech", "studio", "openai"],
        label="Extras (mech: inside the model; studio; openai: the remote GPU cell)",
    )
    python_version = mo.ui.text(value=str(args.get("python-version") or "3.12"), label="Python")
    use_here = mo.ui.checkbox(
        value=bool(kit_here),
        label="Take the campaign kit from this notebook's folder",
        disabled=not kit_here,
    )
    mo.vstack(
        [
            mo.md("## 1. Install"),
            source,
            repo,
            mo.hstack([ref, python_version], justify="start"),
            version,
            work,
            extras,
            use_here,
        ]
    )
    return extras, python_version, ref, repo, source, use_here, version, work


@app.cell
def _():
    def _smi():
        program = shutil.which("nvidia-smi")
        if program is None:
            return "no nvidia-smi on PATH: no NVIDIA GPU is visible (the cpu profile still runs)"
        query = [program, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"]
        try:
            done = subprocess.run(  # noqa: S603 - nvidia-smi from PATH
                query, capture_output=True, text=True, timeout=20, check=False
            )
        except (OSError, subprocess.SubprocessError) as error:
            return f"nvidia-smi did not answer: {error}"
        return done.stdout.strip() or done.stderr.strip()

    have_uv = shutil.which("uv") is not None
    _free = shutil.disk_usage(Path.home()).free / 2**30
    _token = "set" if os.environ.get("HF_TOKEN") else "not set (the gated Llama cells are skipped)"
    machine = [
        f"GPU: {_smi()}",
        f"uv: {'found' if have_uv else 'not found: python -m venv and pip are used instead'}",
        f"git: {'found' if shutil.which('git') else 'NOT FOUND (needed to fetch the repository)'}",
        f"free disk in the home folder: {_free:.0f} GiB (blackwell96 downloads about 127 GiB)",
        f"HF_TOKEN: {_token}",
    ]
    mo.md("**This machine**\n\n" + "\n".join(f"- {line}" for line in machine))
    return (have_uv,)


@app.cell
def _(
    extras,
    have_uv,
    kit_here,
    python_version,
    ref,
    repo,
    source,
    use_here,
    version,
    work,
):
    steps, env_python, kit = install_plan(
        source.value,
        repo.value.strip(),
        ref.value.strip(),
        version.value.strip(),
        work.value.strip(),
        list(extras.value),
        python_version.value.strip(),
        have_uv,
        kit_here if use_here.value else "",
    )
    work_dir = Path(work.value.strip()).expanduser()
    install_button = mo.ui.run_button(label="Install", kind="success")
    mo.vstack(
        [
            mo.md(
                "The install runs these commands:\n\n```bash\n"
                + "\n".join(shlex.join(s["argv"]) for s in steps)
                + "\n```"
                if steps
                else "Nothing to install: the existing environment is used as it is."
            ),
            install_button,
        ]
    )
    return env_python, install_button, kit, steps, work_dir


@app.cell
def _(autorun, env_python, install_button, kit, script_mode, steps, work_dir):
    _log = work_dir / "install.log"
    _ready = Path(env_python).is_file() and (Path(kit) / "run_campaign.py").is_file()
    install_error = None
    if install_button.value or (autorun and not _ready):
        work_dir.mkdir(parents=True, exist_ok=True)
        with mo.status.spinner(title="Installing (the first time downloads a few GiB)"):
            _ok, _failed = run_steps(steps, _log)
        if not _ok:
            install_error = f"`{shlex.join(_failed['argv'])}` failed; see {_log}"
        _ready = Path(env_python).is_file() and (Path(kit) / "run_campaign.py").is_file()
    installed = _ready and install_error is None
    if script_mode:
        print(f"install: {'ready' if installed else install_error or 'not installed'}")
    mo.stop(
        not installed,
        mo.callout(
            mo.md(
                (install_error or "Not installed yet: press **Install**.")
                + (f"\n\n```text\n{text_tail(_log, 25)}\n```" if _log.is_file() else "")
            ),
            kind="danger" if install_error else "warn",
        ),
    )
    mo.callout(mo.md(f"Ready: `{env_python}`, kit `{kit}`"), kind="success")
    return (installed,)


@app.cell
def _(args, installed, kit):
    mo.stop(not installed)
    profiles, groups, excluded = read_matrix(kit)
    _wanted = str(args.get("profile") or ("blackwell96" if "blackwell96" in profiles else "cpu"))
    profile = mo.ui.dropdown(
        options=list(profiles), value=_wanted if _wanted in profiles else None, label="Profile"
    )
    return excluded, groups, profile, profiles


@app.cell
def _(args, excluded, groups, profile, profiles, work_dir):
    mo.stop(profile.value is None, mo.md("Choose a profile."))
    _mine = [g for g, where in groups.items() if profile.value in where]
    _only = [x for x in str(args.get("only") or "").split(",") if x]
    group_choice = mo.ui.multiselect(
        options=_mine,
        value=[g for g in _only if g in _mine],
        label="Cell groups (none chosen: the profile's default set)",
        full_width=True,
    )
    patterns = mo.ui.text(
        value=",".join(g for g in _only if g not in _mine),
        label="More cells, as id patterns (for example `full.*,edge.*`)",
        full_width=True,
    )
    budget = mo.ui.number(
        start=0,
        stop=10000,
        step=5,
        value=float(args.get("budget-minutes") or 0),
        label="Time budget in minutes (0: the profile's own)",
    )
    rerun_failed = mo.ui.checkbox(label="Run failed and flagged cells again")
    allow_cpu = mo.ui.checkbox(label="Run a GPU profile without a GPU (records how cells fail)")
    out_dir = work_dir / f"campaign-{profile.value}"
    _skipped = excluded.get(profile.value, [])
    mo.vstack(
        [
            mo.md(f"## 2. Choose\n\n**{profile.value}**: {profiles[profile.value]}"),
            profile,
            group_choice,
            patterns,
            mo.hstack([budget, rerun_failed, allow_cpu], justify="start"),
            mo.md(
                f"Results go to `{out_dir}`. Running again continues: finished cells are skipped."
                + (f" Not in the default set: {', '.join(_skipped)}." if _skipped else "")
            ),
        ]
    )
    return allow_cpu, budget, group_choice, out_dir, patterns, rerun_failed


@app.cell
def _(
    allow_cpu,
    budget,
    env_python,
    group_choice,
    kit,
    out_dir,
    patterns,
    profile,
    rerun_failed,
):
    _only = list(group_choice.value) + [x.strip() for x in patterns.value.split(",") if x.strip()]
    command = campaign_argv(
        env_python,
        kit,
        profile.value,
        _only,
        out_dir,
        budget.value,
        rerun_failed.value,
        allow_cpu.value,
    )
    _listed = subprocess.run(  # noqa: S603 - the kit's runner, with --list
        [*command, "--list"], capture_output=True, text=True, check=False, cwd=Path(kit).parents[1]
    )
    planned = max(0, len(_listed.stdout.splitlines()) - 1) if _listed.returncode == 0 else 0
    run_button = mo.ui.run_button(label="Start campaign", kind="success")
    stop_button = mo.ui.run_button(label="Stop (Ctrl-C to the runner)", kind="danger")
    mo.vstack(
        [
            mo.md(
                "## 3. Run\n\n"
                + (
                    f"{planned} cells:\n\n```bash\n{shlex.join(command)}\n```"
                    if _listed.returncode == 0
                    else f"The runner refused:\n\n```text\n{_listed.stderr.strip()}\n```"
                )
            ),
            mo.hstack([run_button, stop_button], justify="start"),
        ]
    )
    return command, planned, run_button, stop_button


@app.cell
def _(
    autorun,
    command,
    kit,
    out_dir,
    run_button,
    state,
    stop_button,
    work_dir,
):
    def _running():
        return state["proc"] is not None and state["proc"].poll() is None

    if (run_button.value or autorun) and not _running():
        work_dir.mkdir(parents=True, exist_ok=True)
        state["log"] = work_dir / f"runner-{out_dir.name}.log"
        with state["log"].open("ab") as _handle:
            state["proc"] = subprocess.Popen(  # noqa: S603 - the kit's runner
                command,
                cwd=Path(kit).parents[1],
                stdout=_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        state["out"] = out_dir
        if autorun:  # as a script: wait, there is no page to refresh
            state["proc"].wait()
    if stop_button.value and _running():
        os.killpg(state["proc"].pid, signal.SIGINT)
    refresh = mo.ui.refresh(options=["2s", "5s", "30s"], default_interval="5s", label="Refresh")
    refresh  # noqa: B018 - a cell's last expression is what marimo shows
    return (refresh,)


@app.cell
def _(out_dir, planned, refresh, script_mode, state):
    refresh.value  # noqa: B018 - reading it reruns this cell at every refresh
    _proc = state["proc"]
    _active = _proc is not None and _proc.poll() is None
    data = read_state(state["out"] or out_dir)
    _rows = table_rows(data) if data else []
    _counts = tally(data) if data else {}
    _done = sum(_counts.get(s, 0) for s in ("pass", "flag", "fail", "skip"))
    _line = (
        ("**running**" if _active else "**not running**")
        + (
            f" (the runner ended with exit code {_proc.returncode})"
            if _proc and not _active
            else ""
        )
        + f": {_done} of {max(planned, len(_rows))} cells done; "
        + (", ".join(f"{n} {s}" for s, n in _counts.items() if n) or "nothing yet")
    )
    _log = text_tail(state["log"], 12) if state["log"] else ""
    _problems = problems(data) if data else []
    _details = {
        f"{p['cell']}: {p['status']} ({p['class']})": mo.md(
            "\n".join(f"- {f}" for f in p["findings"])
            + ("\n\n```text\n" + "\n".join(p["tail"]) + "\n```" if p["tail"] else "")
            + "\n\nReproduce (from the repository root, in the environment under test):\n\n"
            + "```bash\n"
            + "\n".join(p["repro"])
            + "\n```"
        )
        for p in _problems
    }
    if script_mode:
        print(_line.replace("**", ""))
        for _row in _rows:
            print(f"  {_row['cell']:44} {_row['status']:8} {_row['class']}")
        for _p in _problems:
            print(f"  {_p['status'].upper()} {_p['cell']}: " + "; ".join(_p["findings"]))
            for _command in _p["repro"]:
                print(f"      {_command}")
    mo.vstack(
        [
            mo.md(_line),
            mo.ui.table(_rows, selection=None, page_size=50) if _rows else mo.md(""),
            mo.md(f"### Failures and flags ({len(_problems)})") if _problems else mo.md(""),
            mo.accordion(_details, multiple=True) if _details else mo.md(""),
            mo.md(f"Runner output:\n\n```text\n{_log}\n```") if _log else mo.md(""),
        ]
    )
    return (data,)


@app.cell
def _(data, out_dir, state):
    _out = Path(state["out"] or out_dir)
    mo.stop(data is None, mo.md("## 4. Download\n\nNothing to download yet."))
    mo.vstack(
        [
            mo.md(f"## 4. Download\n\nThe files are in `{_out}`."),
            mo.hstack(
                [
                    mo.download(
                        data=(_out / "campaign.json").read_bytes(),
                        filename="campaign.json",
                        label="campaign.json",
                    ),
                    mo.download(
                        data=(_out / "campaign.md").read_bytes(),
                        filename="campaign.md",
                        label="campaign.md",
                    ),
                    mo.download(
                        data=lambda: result_zip(_out),
                        filename=f"{_out.name}.zip",
                        label="zip (both, and every cell's output)",
                    ),
                ],
                justify="start",
            ),
        ]
    )


if __name__ == "__main__":
    app.run()

"""Campaign cell: execute a notebook without a browser, with some of its settings replaced.

    python run_notebook.py examples/colab_t4.ipynb --work DIR --set QUICK=True \
        --set 'MODEL="hf/Qwen/Qwen2.5-0.5B-Instruct"' --colab-results

``--set NAME=EXPR`` replaces the first top-level line ``NAME = ...`` of the notebook with
``NAME = EXPR`` (a setting that is not found is an error: the notebook changed). The notebook runs
with DIR as its current folder (so its run folders land there, outside the source tree), and the
executed copy is written to ``DIR/executed.ipynb`` whether it finished or not.

``--colab-results`` is for examples/colab_t4.ipynb: one more cell prints the notebook's own
``RESULTS`` table, and a setting that did not complete or did not verify makes this cell fail.
Needs ``nbclient`` and ``ipykernel``, and ``ipywidgets`` (Inspect asks for it in a notebook).
Exit code 0: every cell ran; 1: a cell raised (its error is printed), or a setting of the Colab
notebook did not complete.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPORT = (
    "import json as _json\n"
    "print('CAMPAIGN_RESULTS ' + _json.dumps({k: {'status': v['status'], 'verified': "
    "v.get('verified'), 'checks': v['checks'], 'headline': v['headline'], 'seconds': "
    "round(v['seconds'], 1)} for k, v in RESULTS.items()}))\n"
)


def replace_setting(nb: dict[str, Any], name: str, expression: str) -> None:
    """Replace the first top-level ``name = ...`` line of a code cell."""
    pattern = re.compile(rf"^{re.escape(name)} = .*$", re.M)
    for cell in nb["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and pattern.search(source):
            cell["source"] = pattern.sub(lambda _: f"{name} = {expression}", source, count=1)
            return
    raise SystemExit(f"the notebook has no top-level line `{name} = ...`")


def main(argv: list[str] | None = None) -> int:
    """Execute the notebook; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="NAME=EXPR")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per notebook cell.")
    parser.add_argument("--colab-results", action="store_true")
    args = parser.parse_args(argv)

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    nb = nbformat.read(args.notebook, as_version=4)
    for item in args.settings:
        name, expression = item.split("=", 1)
        replace_setting(nb, name, expression)
    if args.colab_results:
        nb.cells.append(nbformat.v4.new_code_cell(REPORT))
    args.work.mkdir(parents=True, exist_ok=True)
    client = NotebookClient(
        nb,
        timeout=args.timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(args.work)}},
    )
    error: str | None = None
    try:
        client.execute()
    except CellExecutionError as failure:
        error = str(failure)[-3000:]
    nbformat.write(nb, args.work / "executed.ipynb")

    text = "\n".join(
        str(o.get("text", ""))
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream"
    )
    (args.work / "notebook-output.txt").write_text(text, encoding="utf-8")
    result: dict[str, Any] = {"notes": {"cells": len(nb.cells)}}
    problems: list[str] = []
    if error is not None:
        problems.append("a notebook cell raised an error")
        print(error, file=sys.stderr)
    if args.colab_results and error is None:
        line = next((x for x in text.splitlines() if x.startswith("CAMPAIGN_RESULTS ")), None)
        rows: dict[str, Any] = json.loads(line.split(" ", 1)[1]) if line else {}
        result["notes"]["settings"] = rows
        if not rows:
            problems.append("the notebook reported no results")
        for name, row in rows.items():
            print(
                f"{name}: {row['status']}; verified: {row['verified']}; {row['checks']}; "
                f"{row['headline']}; {row['seconds']} s"
            )
            if not str(row["status"]).startswith("completed"):
                problems.append(f"{name}: {row['status']}")
            elif not row["verified"]:
                problems.append(f"{name}: the run folder did not verify")
    result["findings"] = problems
    Path("result.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

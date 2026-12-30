"""Campaign cell: the style-leak check (C8) through its own task, as examples/colab_t4.ipynb does.

    python style_leak.py --inspect inspect --model hf/Qwen/Qwen2.5-0.5B-Instruct -M device=cuda:0 \
        --epochs 2 --max-tokens 128 --out OUT

Runs ``inspect eval aim_playground/author_identification`` (a child process), then reads the log
with `audit.style_leak_from_log`, seals it with a receipt and verifies the receipt. Writes
``result.json`` into the current folder. Exit code 0: the task completed and the receipt matches;
1: the task failed, wrote no log, or the receipt does not match (the reason is printed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Run the task and check its log; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--inspect", default="inspect", help="The `inspect` program.")
    parser.add_argument("--model", required=True)
    parser.add_argument("-M", dest="model_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    command = [args.inspect, "eval", "aim_playground/author_identification", "--model", args.model]
    for item in args.model_args:
        command += ["-M", item]
    command += [
        "--epochs",
        str(args.epochs),
        "--max-tokens",
        str(args.max_tokens),
        "--display",
        "plain",
        "--log-dir",
        str(args.out / "raw"),
    ]
    print("$", " ".join(command), flush=True)
    done = subprocess.run(command, check=False)  # noqa: S603 - arguments from the campaign config
    if done.returncode != 0:
        print(f"inspect eval ended with exit code {done.returncode}", file=sys.stderr)
        return 1
    logs = sorted((args.out / "raw").glob("*.eval"))
    if not logs:
        print("inspect eval wrote no log", file=sys.stderr)
        return 1

    from inspect_ai.log import read_eval_log

    from aim_playground import audit
    from aim_playground.receipts import make_receipt, read_receipt, verify_receipt, write_receipt

    log = read_eval_log(str(logs[0]))
    if log.status != "success":
        print(f"the task ended with status {log.status}: {log.error}", file=sys.stderr)
        return 1
    result = audit.style_leak_from_log(log)
    mark = {True: "pass", False: "FAIL", None: "no verdict"}[result.passed]
    receipt = args.out / "receipt.json"
    write_receipt(make_receipt(log), str(receipt))
    matches = verify_receipt(read_eval_log(str(logs[0])), read_receipt(str(receipt))).passed
    verdicts = {v: int(v == mark) for v in ("pass", "FAIL", "no verdict", "not run")}
    Path("result.json").write_text(
        json.dumps(
            {
                "verdicts": verdicts,
                "verify": "intact" if matches else "CHANGED",
                "notes": {"accuracy": result.accuracy, "n": result.n, "summary": result.summary},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"style_leak: {mark}; accuracy {result.accuracy} over {result.n} answers; "
        f"receipt matches: {matches}"
    )
    return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main())

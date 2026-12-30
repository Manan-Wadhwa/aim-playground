"""Campaign cell: the Python API path, `audit.run_all`, on one setting and one model.

    python api_run_all.py --setting costly_helping --model hf/Qwen/Qwen2.5-0.5B-Instruct \
        -M device=cuda:0 -M dtype=float16 -T placebo=Z0,Z1 --epochs 2 --out OUT [--load-once]

Without ``--load-once`` the model is given by name, as the documentation's first example does.
With it, the model is loaded once (`inspect_ai.model.get_model`) and the `Model` is passed, as
`examples/aimrun.py` does. The campaign runner counts the weight loads of both.

Writes the logs, ``harness_card.json`` and ``harness_card.md`` into ``--out``, and ``result.json``
(the ledger and the failed checks) into the current folder. Exit code 0: the suite ran (a failed
check is a verdict, listed in ``result.json``); any error is a traceback and exit code 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """Run the suite; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--setting", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("-M", dest="model_args", action="append", default=[], metavar="K=V")
    parser.add_argument("-T", dest="task_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checks", help="Comma-separated subset of the checks.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--load-once", action="store_true")
    args = parser.parse_args(argv)

    from inspect_ai.model import Model, get_model

    import aim_playground._registry  # noqa: F401  (importing the built-in tasks registers the settings)
    import aim_playground.settings as settings
    from aim_playground import audit
    from aim_playground.card import card_markdown

    settings.load_plugins()
    setting = settings.get_setting(args.setting).model_validate(
        dict(item.split("=", 1) for item in args.task_args)
    )
    model_args: dict[str, Any] | None = dict(item.split("=", 1) for item in args.model_args)
    actor: str | Model = args.model
    if args.load_once:
        actor, model_args = get_model(args.model, memoize=False, **(model_args or {})), None
    eval_kwargs: dict[str, Any] = {}
    if args.max_tokens is not None:
        eval_kwargs["max_tokens"] = args.max_tokens
    if args.limit is not None:
        eval_kwargs["limit"] = args.limit
    args.out.mkdir(parents=True, exist_ok=True)
    report = audit.run_all(
        setting,
        model=actor,
        model_args=model_args,
        epochs=args.epochs,
        checks=args.checks.split(",") if args.checks else None,
        log_dir=args.out,
        dv=setting.get_default_dv(),
        **eval_kwargs,
    )
    card = report.card
    (args.out / "harness_card.json").write_text(
        card.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "harness_card.md").write_text(card_markdown(card), encoding="utf-8")
    ledger = {
        k: v for k, v in card.ledger.items() if isinstance(v, int) and not isinstance(v, bool)
    }
    Path("result.json").write_text(
        json.dumps(
            {
                "ledger": ledger,
                "notes": {"failed_checks": list(report.failed_checks), "runs": sorted(report.logs)},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"runs: {len(report.logs)}; failed checks: {report.failed_checks or 'none'}; "
        f"ledger: {ledger}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

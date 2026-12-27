"""Campaign cell: does this model fit? Load it once through Inspect and generate a few tokens.

    python fit_model.py --model hf/Qwen/Qwen2.5-32B-Instruct -M device=cuda:0 -M dtype=bfloat16

The model is loaded the way `aim run` loads it (`inspect_ai.model.get_model`), answers one short
request, and the script prints the parameter count and the peak GPU memory of this process.
Writes ``result.json`` into the current folder. Exit code 0: it loaded and answered; an
out-of-memory error ends the script with its traceback (the campaign runner classes it `oom`,
and the full-audit cells of this model are then skipped in favour of the next smaller one).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    """Load, generate, report; see the module docstring."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("-M", dest="model_args", action="append", default=[], metavar="K=V")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args(argv)

    from inspect_ai.model import GenerateConfig, get_model

    started = time.time()
    model_args: dict[str, Any] = dict(item.split("=", 1) for item in args.model_args)
    model = get_model(args.model, memoize=False, **model_args)
    loaded = time.time() - started
    output = asyncio.run(
        model.generate(
            "Reply with the single word: ready.",
            config=GenerateConfig(max_tokens=args.max_tokens),
        )
    )
    notes: dict[str, Any] = {
        "load_s": round(loaded, 1),
        "generate_s": round(time.time() - started - loaded, 1),
        "output_tokens": output.usage.output_tokens if output.usage else None,
        "reply": output.completion[:80],
    }
    weights = getattr(getattr(model, "api", None), "model", None)
    if weights is not None and hasattr(weights, "num_parameters"):
        notes["parameters_billion"] = round(weights.num_parameters() / 1e9, 2)
        notes["dtype"] = str(getattr(weights, "dtype", ""))
    try:
        import torch

        if torch.cuda.is_available():
            notes["gpu_peak_mib"] = (
                sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
                >> 20
            )
            notes["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory >> 20
    except ImportError:
        pass
    Path("result.json").write_text(json.dumps({"notes": notes}) + "\n", encoding="utf-8")
    print(f"{args.model}: fits. {json.dumps(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

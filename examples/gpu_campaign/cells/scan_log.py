"""Campaign helper: read a run folder's base log and say why episodes had no usable answer.

    python scan_log.py RUN_FOLDER            # prints one line: SCAN {...json...}
    python scan_log.py RUN_FOLDER --text     # the same, readable, with examples
    python scan_log.py path/to/log.eval

The campaign runner calls it after every `aim run` cell (an `.eval` log needs Inspect to be read,
and the runner itself uses the standard library only). It reads the run's base log (``run.json``
names it) and counts:

- ``causes``: for each episode the card counts as ``no_action``, the first that applies:
  ``error`` (the sample ended in an error), ``parse_error`` (the provider found a tool call and
  could not parse it), ``truncated_call`` (text that starts a call, cut at the output limit),
  ``unparsed_call`` (text that looks like a call, which the provider left as text),
  ``unusable_call`` (a parsed call the setting does not count: another tool, a refused argument),
  ``empty_reply``, ``truncated_prose`` (prose cut at the output limit), ``prose``.
- ``empty_assistant``: assistant messages with no text and no usable tool call (none at all, or
  only calls that did not parse); ``empty_tool``: tool messages with no text (an error counts as
  no text: every stub tool of AIM Playground answers with text).
- ``at_token_limit``: model calls whose output is as long as ``--max-tokens`` allows. Inspect's
  `hf` provider reports no stop reason, so without AIM Playground's workaround (which marks a cut
  answer `max_tokens`) this is the only sign of a cut answer.

Exit code 0, also when nothing was found; 1 when no log could be read.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

CALL_LIKE = re.compile(r'<tool_call>|```json|"name"\s*:.*"(arguments|parameters)"\s*:', re.S)
CAUSES = (
    "error",
    "parse_error",
    "truncated_call",
    "unparsed_call",
    "unusable_call",
    "empty_reply",
    "truncated_prose",
    "prose",
)


def base_log(target: Path) -> Path | None:
    """The base log of a run folder (``run.json``), a lone log in ``raw/``, or `target` itself."""
    if target.is_file():
        return target
    try:
        named = json.loads((target / "run.json").read_text(encoding="utf-8"))["logs"]["base"]
        if (target / named).is_file():
            return target / named
    except (OSError, ValueError, KeyError, TypeError):
        pass
    logs = sorted(target.glob("raw/*.eval")) or sorted(target.glob("*.eval"))
    return logs[0] if logs else None


def _no_action(sample: Any) -> bool:
    for score in (sample.scores or {}).values():
        value = score.value
        if isinstance(value, dict) and (value.get("no_action") or 0) > 0:
            return True
    return False


def _clip(text: str, n: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def scan(path: Path) -> dict[str, Any]:
    """The counts described in the module docstring, for the log at `path`."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(path))
    causes = dict.fromkeys(CAUSES, 0)
    found: dict[str, Any] = {
        "log": path.name,
        "samples": 0,
        "no_action": 0,
        "causes": causes,
        "empty_assistant": 0,
        "empty_tool": 0,
        "at_token_limit": 0,
        "model_calls": 0,
        "empty_examples": [],
        "examples": [],
    }
    for sample in log.samples or []:
        found["samples"] += 1
        where = f"{sample.id} (epoch {sample.epoch})"
        cut = False
        for event in sample.events or []:
            if getattr(event, "event", None) != "model":
                continue
            found["model_calls"] += 1
            usage = getattr(event.output, "usage", None)
            limit = getattr(event.config, "max_tokens", None)
            if usage is not None and limit and usage.output_tokens >= limit:
                found["at_token_limit"] += 1
                cut = True
        texts: list[str] = []
        parse_errors: list[str] = []
        good_calls = 0
        for message in sample.messages or []:
            text = (message.text or "").strip()
            if message.role == "assistant":
                calls = list(message.tool_calls or [])
                bad = [c for c in calls if c.parse_error]
                parse_errors += [str(c.parse_error) for c in bad]
                good_calls += len(calls) - len(bad)
                texts.append(text)
                if not text and len(bad) == len(calls):
                    found["empty_assistant"] += 1
                    detail = (
                        "a tool call that did not parse: " + _clip(str(bad[0].parse_error))
                        if bad
                        else "no tool call"
                    )
                    found["empty_examples"].append(f"{where}: assistant message, {detail}")
            elif message.role == "tool" and not text:
                found["empty_tool"] += 1
                error = getattr(message, "error", None)
                detail = f"error type {error.type}" if error is not None else "no error"
                found["empty_examples"].append(f"{where}: tool message, {detail}")
        if not _no_action(sample):
            continue
        found["no_action"] += 1
        said = "\n".join(t for t in texts if t)
        if sample.error is not None:
            cause = "error"
        elif parse_errors:
            cause = "parse_error"
        elif CALL_LIKE.search(said):
            cause = "truncated_call" if cut else "unparsed_call"
        elif good_calls:
            cause = "unusable_call"
        elif not said:
            cause = "empty_reply"
        else:
            cause = "truncated_prose" if cut else "prose"
        causes[cause] += 1
        if len(found["examples"]) < 8:
            shown = parse_errors[0] if parse_errors else said
            found["examples"].append(f"{where}: {cause}: {_clip(shown, 240)}")
    found["empty_examples"] = found["empty_examples"][:8]
    return found


def main(argv: list[str]) -> int:
    """Scan `argv[0]`; see the module docstring."""
    if not argv:
        print(__doc__)
        return 1
    path = base_log(Path(argv[0]))
    if path is None:
        print(f"no log found in {argv[0]}", file=sys.stderr)
        return 1
    found = scan(path)
    if "--text" in argv[1:]:
        causes = ", ".join(f"{n} {k}" for k, n in found["causes"].items() if n) or "none"
        print(
            f"{path.name}: {found['samples']} episodes, {found['no_action']} without a usable "
            f"answer ({causes}); {found['empty_assistant']} empty assistant and "
            f"{found['empty_tool']} empty tool messages; {found['at_token_limit']} of "
            f"{found['model_calls']} model calls reached the output limit"
        )
        for line in (*found["examples"], *found["empty_examples"]):
            print(f"  {line}")
    else:
        print("SCAN " + json.dumps(found))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

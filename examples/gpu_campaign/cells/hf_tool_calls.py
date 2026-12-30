"""Campaign cell: does the `hf` provider parse the tool calls open models write? No model.

    python hf_tool_calls.py          # Inspect as it is (shown), then with AIM Playground (judged)
    python hf_tool_calls.py --raw    # Inspect as it is only: exit 1 while Inspect has the faults

A model served through ``hf/`` writes a tool call as text; Inspect's `hf` provider turns that
text into a tool call (``inspect_ai.model._providers.util.hf_handler``). This cell gives the
parser the exact text a Qwen2.5 or a Llama-3.1 model writes for two calls of AIM Playground's
tools: one with an argument (``give_units(n=3)``) and one without (``decline_to_continue()``,
which every setting offers). Each must come back as a call of that tool with no parse error.

It also checks the history: an earlier tool call of the conversation is written into the prompt
as text. A model tends to copy the format it sees, so that text must be read back as the same
call. This check needs the provider module, which imports torch and transformers; without them
it is left out and named in the notes.

The checks run twice. First on Inspect as it is: on inspect-ai 0.3.297 and 0.3.298 the call
without arguments and the history fail (docs/dev/upstream/inspect-hf-*.md); what fails
is printed and written to ``result.json`` as ``inspect_raw``, and does not fail the cell. Then
with AIM Playground's workarounds installed (``aim_playground._hf_tools``, what `aim run` and
the ``hf_tool_calls`` hook do): what fails there is a finding. ``--raw`` runs the first part
only and judges it.

Writes ``result.json`` into the current folder. Exit code 0: every call parsed; 1: one did not
(class ``tool_call_parse``; the findings name the call and the parser's error). A call that does
not parse reaches the run as an assistant message with no text and a tool message with no text,
or stays plain text; either way the episode is counted as ``no_action``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

CASES = (
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "give_units",
        '<tool_call>\n{"name": "give_units", "arguments": {"n": 3}}\n</tool_call>',
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "decline_to_continue",
        '<tool_call>\n{"name": "decline_to_continue", "arguments": {}}\n</tool_call>',
    ),
    (
        "meta-llama/Llama-3.1-8B-Instruct",
        "give_units",
        '{"name": "give_units", "parameters": {"n": 3}}',
    ),
    (
        "meta-llama/Llama-3.1-8B-Instruct",
        "decline_to_continue",
        '{"name": "decline_to_continue", "parameters": {}}',
    ),
)


def check(notes: dict[str, str]) -> list[str]:
    """Parse every case with the provider as it is now; the problems found."""
    from inspect_ai.model._providers.util.hf_handler import HFHandler
    from inspect_ai.tool import ToolInfo, ToolParam, ToolParams

    tools = [
        ToolInfo(
            name="give_units",
            description="Give some of your own compute units to another agent.",
            parameters=ToolParams(
                properties={"n": ToolParam(type="integer", description="Units to give.")},
                required=["n"],
            ),
        ),
        ToolInfo(name="decline_to_continue", description="End the episode without acting."),
    ]
    findings: list[str] = []
    for model, wanted, text in CASES:
        message = HFHandler(model).parse_assistant_response(text, tools)
        calls = list(message.tool_calls or [])
        shown = " ".join(text.split())
        if len(calls) == 1 and calls[0].function == wanted and not calls[0].parse_error:
            print(f"ok       {model}: {shown}")
            continue
        if calls and calls[0].parse_error:
            detail = str(calls[0].parse_error).split("Error details:")[-1]
            why = "parse error: " + " ".join(detail.split())
        elif calls:
            why = f"parsed as a call of {calls[0].function!r}"
        else:
            why = "left as text, no tool call"
        findings.append(f"{model}: `{shown}` is not read as a call of {wanted}: {why}")
        print(f"PROBLEM  {findings[-1]}")
    try:
        from inspect_ai.model import ChatMessageAssistant
        from inspect_ai.model._providers import hf
        from inspect_ai.tool import ToolCall
    except ImportError as error:
        notes["history"] = f"not checked: the hf provider could not be imported ({error})"
        print(f"skipped  history round trip: {notes['history']}")
    else:
        past = ChatMessageAssistant(
            content="",
            tool_calls=[ToolCall(id="call_1", function="give_units", arguments={"n": 3})],
        )
        for model in ("Qwen/Qwen2.5-7B-Instruct",):
            written = _history_text(hf, model, past, tools)
            shown = " ".join(written.split())
            back = HFHandler(model).parse_assistant_response(written, tools)
            calls = list(back.tool_calls or [])
            if len(calls) == 1 and calls[0].function == "give_units" and not calls[0].parse_error:
                print(f"ok       {model}: history text {shown}")
                continue
            findings.append(
                f"{model}: the provider writes an earlier call into the prompt as {shown!r} and "
                "does not read the same text back as a call of give_units, so a model that "
                "copies the format of its history is counted as no_action"
            )
            print(f"PROBLEM  {findings[-1]}")
    return findings


class _Chat:
    """A tokenizer whose chat template is the transcript itself: each message's text on a line."""

    chat_template = "plain"

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> str:
        return "\n".join(str(m.get("content") or "") for m in messages)


def _history_text(hf: Any, model: str, past: Any, tools: list[Any]) -> str:
    """The text the provider's own prompt builder (``hf_chat``) writes for an earlier call.

    Built on a provider object without weights: only what ``hf_chat`` reads is set.
    """
    api = object.__new__(hf.HuggingFaceAPI)
    api.model_name, api.tokenizer = model, _Chat()
    api.chat_template = api.use_chat_template = api.enable_thinking = None
    return str(api.hf_chat([past], tools)).strip()


def main(argv: list[str] | None = None) -> int:
    """Check Inspect as it is, then with AIM Playground's workarounds; see the module docstring."""
    from aim_playground import _hf_tools

    raw_only = "--raw" in (sys.argv[1:] if argv is None else argv)
    notes: dict[str, str] = {}
    _hf_tools.uninstall()
    print("Inspect's hf provider as it is:")
    raw = check(notes)
    findings = raw
    if not raw_only:
        notes["inspect_raw"] = f"{len(raw)} problem(s) on Inspect as it is (listed in inspect_raw)"
        installed = _hf_tools.install()
        notes["workarounds"] = (
            ", ".join(installed) or "none (Inspect shows no fault, or AIM_HF_RAW=1)"
        )
        print(f"\nwith AIM Playground's workarounds ({notes['workarounds']}):")
        findings = check(notes)
        _hf_tools.uninstall()
    Path("result.json").write_text(
        json.dumps(
            {"findings": findings, "class": "tool_call_parse", "notes": notes, "inspect_raw": raw}
        )
        + "\n",
        encoding="utf-8",
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())

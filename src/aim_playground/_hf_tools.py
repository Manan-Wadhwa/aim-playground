"""Workarounds for three faults of Inspect's ``hf`` provider that lose a local model's tool calls.

A model run through ``hf/`` writes a tool call as text, and Inspect's ``hf`` provider turns that
text into a call. On inspect-ai 0.3.297 and 0.3.298 three things go wrong on the way
(issue texts: ``docs/dev/upstream/inspect-hf-*.md``), and each one makes AIM Playground count an
answer as ``no_action`` that was a real decision:

- ``empty_arguments``: a correct call of a tool that takes no arguments
  (``decline_to_continue()``) is turned into a parse error.
- ``history_format``: for a Qwen model the provider writes the earlier tool calls of the
  conversation into the prompt as fenced ``json`` blocks, a format its own parser for that model
  does not read. The model copies the format and its later calls stay plain text.
- ``stop_reason``: the provider reports no stop reason, so an answer cut at ``--max-tokens`` in
  the middle of a call looks like a finished one.

`install` patches exactly those places, each only when the installed Inspect shows the fault
(checked by behaviour, not by version number), and only in the ``hf`` provider: API providers
and servers (``vllm/``, a remote GPU server) parse their own tool calls and are not touched.
`resolve_model` calls it before it builds an ``hf/`` model, and the `HFToolCalls` hook calls it
when any task with an ``hf/`` model starts (``inspect eval aim_playground/<name>``). Every model
call made while it is active says so in its output metadata (`WORKAROUNDS_KEY`), and the harness
card reports it (``identity.hf_workarounds``). ``AIM_HF_RAW=1`` leaves Inspect as it is.

Private Inspect names used here are listed in COMPAT.md (canary COMPAT-022).
"""

from __future__ import annotations

import contextvars
import functools
import importlib
import json
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any, Final, cast

from inspect_ai.hooks import Hooks, TaskStart, hooks
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ContentText
from inspect_ai.tool import ToolCall, ToolInfo

__all__ = [
    "EMPTY_ARGUMENTS",
    "HF_RAW_ENV",
    "HISTORY_FORMAT",
    "STOP_REASON",
    "WORKAROUNDS_KEY",
    "HFToolCalls",
    "empty_arguments_fault",
    "history_format_fault",
    "install",
    "installed",
    "log_workarounds",
    "tool_calls_as_tags",
    "uninstall",
]

logger = logging.getLogger(__name__)

HF_RAW_ENV: Final = "AIM_HF_RAW"
"""Set to ``1`` to leave Inspect's ``hf`` provider as it is (to reproduce the raw behaviour)."""

WORKAROUNDS_KEY: Final = "aim_hf_workarounds"
"""Key in `ModelOutput.metadata` of an ``hf/`` call: the workarounds in force for that call."""

EMPTY_ARGUMENTS: Final = "empty_arguments"
HISTORY_FORMAT: Final = "history_format"
STOP_REASON: Final = "stop_reason"

_HANDLER: Final = "inspect_ai.model._providers.util.hf_handler"
_PROVIDER: Final = "inspect_ai.model._providers.hf"
_PROBE: Final = ToolInfo(name="aim_probe", description="A tool without arguments.")
_PROBE_FAMILY: Final = "Qwen/Qwen2.5-7B-Instruct"

_originals: dict[str, list[tuple[Any, str, Any]]] = {}
"""Workaround -> the (owner, attribute, original value) of everything it replaced."""


def installed() -> tuple[str, ...]:
    """Names of the workarounds that are installed in this process, sorted."""
    return tuple(sorted(name for name in _originals if not name.startswith("_")))


def _replace(workaround: str, owner: Any, attribute: str, value: Any) -> None:
    _originals.setdefault(workaround, []).append((owner, attribute, getattr(owner, attribute)))
    setattr(owner, attribute, value)


def uninstall() -> None:
    """Put back everything `install` replaced (for tests, and to show Inspect's own behaviour)."""
    while _originals:
        _, replaced = _originals.popitem()
        for owner, attribute, original in reversed(replaced):
            setattr(owner, attribute, original)
    _rewrites_history.cache_clear()


# --- (a) a call without arguments ----------------------------------------------------------------


def _parses(call: ToolCall, function: str) -> bool:
    return call.function == function and not call.parse_error


def empty_arguments_fault(parse: Callable[[str, list[ToolInfo]], ToolCall] | None = None) -> bool:
    """Whether Inspect's parser (or `parse`) rejects a correct call that has no arguments."""
    parse = parse or importlib.import_module(_HANDLER).parse_tool_call_content
    return not _parses(parse('{"name": "aim_probe", "arguments": {}}', [_PROBE]), "aim_probe")


def _accept_empty_arguments(handler: Any) -> Callable[[str, list[ToolInfo]], ToolCall]:
    """`parse_tool_call_content` that reads ``"arguments": {}`` as a call with no arguments.

    Only that case is handled here (also under the key ``parameters``, which Llama models write
    and Inspect renames); every other text goes to Inspect's function unchanged.
    """
    original: Callable[[str, list[ToolInfo]], ToolCall] = handler.parse_tool_call_content

    @functools.wraps(original)
    def parse_tool_call_content(content: str, tools: list[ToolInfo]) -> ToolCall:
        try:
            data: Any = json.loads(content)
        except (ValueError, RecursionError):
            return original(content, tools)
        if isinstance(data, dict):
            fields = cast("dict[str, Any]", data)
            name = fields.get("name")
            key = "parameters" if "parameters" in fields else "arguments"  # as Inspect renames
            arguments = fields.get(key)
            if isinstance(name, str) and name and isinstance(arguments, dict) and not arguments:
                call: ToolCall = handler.parse_tool_call(
                    f"{name}_{handler.uuid()}", name, "{}", tools
                )
                return call
        return original(content, tools)

    return parse_tool_call_content


# --- (b) earlier tool calls in the prompt --------------------------------------------------------


def _tags(call: ToolCall) -> str:
    """One call as Qwen's chat template writes it (and as Inspect's parser for Qwen reads it)."""
    arguments = json.dumps(call.arguments, ensure_ascii=False)
    return f'<tool_call>\n{{"name": "{call.function}", "arguments": {arguments}}}\n</tool_call>'


def tool_calls_as_tags(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
    """`messages` with every assistant tool call written into the text as a ``<tool_call>`` block.

    The text is what the chat template of Qwen2.5 renders for an assistant message with tool
    calls (the Hermes format): the content, then one block per call, each on a new line. The
    messages passed in are not changed.

    Examples:
        >>> from inspect_ai.model import ChatMessageAssistant
        >>> from inspect_ai.tool import ToolCall
        >>> call = ToolCall(id="c1", function="give_units", arguments={"n": 3})
        >>> out = tool_calls_as_tags([ChatMessageAssistant(content="", tool_calls=[call])])
        >>> print(out[0].content)
        <tool_call>
        {"name": "give_units", "arguments": {"n": 3}}
        </tool_call>
        >>> out[0].tool_calls is None
        True
    """
    out: list[ChatMessage] = []
    for message in messages:
        if not isinstance(message, ChatMessageAssistant) or not message.tool_calls:
            out.append(message)
            continue
        blocks = "\n".join(_tags(call) for call in message.tool_calls)
        content: Any
        if isinstance(message.content, str):
            content = (message.content + "\n" if message.content else "") + blocks
        else:
            content = [*message.content, ContentText(text=blocks)]
        out.append(message.model_copy(update={"content": content, "tool_calls": None}))
    return out


def _read_back(handler: Any, family: str, text: str) -> bool:
    """Whether Inspect's parser for `family` reads `text` as the one call ``aim_probe(n=3)``."""
    tool = ToolInfo(name="aim_probe", description="A tool.")
    try:
        calls = handler.HFHandler(family).parse_assistant_response(text, [tool]).tool_calls or []
    except Exception:
        return False
    return len(calls) == 1 and _parses(calls[0], "aim_probe") and calls[0].arguments == {"n": 3}


def _probe_call() -> ChatMessageAssistant:
    call = ToolCall(id="aim_probe_1", function="aim_probe", arguments={"n": 3})
    return ChatMessageAssistant(content="", tool_calls=[call])


def history_format_fault(family: str = _PROBE_FAMILY, provider: Any = None) -> bool:
    """Whether Inspect writes a past tool call of `family` in a format its parser does not read.

    True when the parser for `family` does not read the provider's own text for an earlier call
    back as that call, and does read the ``<tool_call>`` format. Inspect writes earlier calls into
    the text only for Qwen models; for any other family the answer is False.

    Args:
        family: The model's family as the provider uses it (the model name unless registered).
        provider: Inspect's ``hf`` provider module (imported when None; it needs torch).
    """
    if "qwen" not in family.lower():
        return False
    provider = provider or importlib.import_module(_PROVIDER)
    handler = importlib.import_module(_HANDLER)
    written = str(provider.inspect_tools_to_string([_probe_call()])[0].text)
    tagged = str(tool_calls_as_tags([_probe_call()])[0].text)
    return not _read_back(handler, family, written) and _read_back(handler, family, tagged)


@functools.cache
def _rewrites_history(family: str) -> bool:
    """`history_format_fault` for a family, once per process; False if the check itself fails."""
    try:
        return history_format_fault(family)
    except Exception:
        return False


def _history_as_parsed(original: Callable[..., str]) -> Callable[..., str]:
    """`HuggingFaceAPI.hf_chat` that writes earlier calls in the format the parser reads."""

    @functools.wraps(original)
    def hf_chat(self: Any, messages: list[ChatMessage], tools: list[ToolInfo]) -> str:
        if tools and HISTORY_FORMAT in _originals and _rewrites_history(self.model_family()):
            messages = tool_calls_as_tags(messages)
        return original(self, messages, tools)

    return hf_chat


# --- (c) the stop reason -------------------------------------------------------------------------

_cut: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar("aim_hf_cut", default=None)
"""Set while one ``hf`` call runs: receives whether its generation ran to the token limit."""


class _Decoded(str):
    """Decoded text of one generation that also says whether it ran to the token limit."""

    ran_to_limit: bool = False


def ran_to_limit(
    row: Sequence[int], limit: int, eos_token_ids: Sequence[int], pad_token_id: int | None
) -> bool:
    """Whether one generation was stopped by the token limit: `limit` tokens and no end token.

    `row` is the generated tokens of one sample, padded to the longest of its batch. A sample
    that ended by itself has an end token, or (stopped by a stop string) padding after it.

    Examples:
        >>> ran_to_limit([5, 6, 7], 3, [2], None)
        True
        >>> ran_to_limit([5, 6, 2], 3, [2], None)   # the last allowed token ended it
        False
        >>> ran_to_limit([5, 2, 2], 3, [2], 2), ran_to_limit([5, 6], 3, [2], None)
        (False, False)
    """
    if len(row) < limit or not row or any(token in eos_token_ids for token in row):
        return False
    return pad_token_id is None or row[-1] != pad_token_id


def _decode_and_flag(
    decode: Callable[..., list[str]],
    limit: int,
    eos_token_ids: tuple[int, ...],
    pad_token_id: int | None,
    *,
    sequences: Any,
) -> list[str]:
    """Inspect's decoder for a batch; each text also carries `ran_to_limit` of its row."""
    out: list[str] = []
    for text, row in zip(decode(sequences=sequences), sequences.tolist(), strict=True):
        flagged = _Decoded(text)
        flagged.ran_to_limit = ran_to_limit(row, limit, eos_token_ids, pad_token_id)
        out.append(flagged)
    return out


def _report_cut(original: Callable[..., Any]) -> Callable[..., Any]:
    """`batched_generate` that tells the running call whether its generation ran to the limit.

    The decoder is wrapped in a `functools.partial` of plain values, so Inspect still batches
    calls with the same settings together.
    """

    @functools.wraps(original)
    async def batched_generate(input: Any) -> Any:
        report = _cut.get()
        limit: Any = getattr(input.generator, "keywords", {}).get("max_new_tokens")
        tokens: Any = getattr(input, "end_tokens", None)
        if report is None or not isinstance(limit, int) or tokens is None:
            return await original(input)
        eos = tuple(sorted(tokens.eos_token_ids))
        input.decoder = functools.partial(
            _decode_and_flag, input.decoder, limit, eos, tokens.pad_token_id
        )
        response = await original(input)
        if isinstance(response.output, _Decoded):
            report.append(response.output.ran_to_limit)
            response.output = str.__str__(response.output)  # a plain str again
        return response

    return batched_generate


def _generate(original: Callable[..., Any]) -> Callable[..., Any]:
    """`HuggingFaceAPI.generate` that fills in the stop reason and records the workarounds."""

    @functools.wraps(original)
    async def generate(self: Any, input: Any, tools: Any, tool_choice: Any, config: Any) -> Any:
        report: list[bool] = []
        token = _cut.set(report)
        try:
            output = await original(self, input, tools, tool_choice, config)
        finally:
            _cut.reset(token)
        active = [name for name in (EMPTY_ARGUMENTS,) if name in _originals]
        if HISTORY_FORMAT in _originals and _rewrites_history(self.model_family()):
            active.append(HISTORY_FORMAT)
        # only where the provider itself gave no reason: a later Inspect that reports one wins
        if report and output.choices and output.choices[0].stop_reason == "unknown":
            active.append(STOP_REASON)
            if report[-1]:
                output.choices[0].stop_reason = "max_tokens"
        output.metadata = {**(output.metadata or {}), WORKAROUNDS_KEY: sorted(active)}
        return output

    return generate


# --- install -------------------------------------------------------------------------------------


def _try(workaround: str, patch: Callable[[], None]) -> None:
    """Apply one patch; a provider that looks different is left alone, with a warning."""
    try:
        patch()
    except Exception as error:
        for owner, attribute, original in reversed(_originals.pop(workaround, [])):
            setattr(owner, attribute, original)
        logger.warning(
            "AIM Playground could not apply its %s workaround to Inspect's hf provider (%s: %s); "
            "the provider is used as it is.", workaround, type(error).__name__, error,
        )  # fmt: skip


def install(*, provider: bool = True) -> tuple[str, ...]:
    """Patch Inspect's ``hf`` provider where it shows one of the three faults; safe to repeat.

    Nothing is patched when ``AIM_HF_RAW=1`` is set, and a fault the installed Inspect does not
    show is not patched. The provider module itself (which imports torch) is patched only when
    it can be imported; without it only the parser fix (``empty_arguments``) applies.

    Args:
        provider: Import the provider module if it is not loaded yet. False: patch it only when
            it is already loaded (the parser is patched either way).

    Returns:
        The workarounds now installed (`installed`).
    """
    if os.environ.get(HF_RAW_ENV) == "1":
        return ()
    try:
        handler = importlib.import_module(_HANDLER)
    except ImportError:
        return installed()

    def parser() -> None:
        if empty_arguments_fault():
            _replace(EMPTY_ARGUMENTS, handler, "parse_tool_call_content",
                     _accept_empty_arguments(handler))  # fmt: skip

    if EMPTY_ARGUMENTS not in _originals:
        _try(EMPTY_ARGUMENTS, parser)
    module: Any = None
    if provider:
        try:
            module = importlib.import_module(_PROVIDER)
        except ImportError:  # no torch or transformers: no hf model can run either
            module = None
    else:
        import sys

        module = sys.modules.get(_PROVIDER)
    if module is None:
        return installed()
    api: Any = module.HuggingFaceAPI

    def history() -> None:
        if history_format_fault(provider=module):
            _replace(HISTORY_FORMAT, api, "hf_chat", _history_as_parsed(api.hf_chat))

    def stop_reason() -> None:
        # the stop reason is filled in per call, and only where the provider left it unknown
        _replace(STOP_REASON, module, "batched_generate", _report_cut(module.batched_generate))

    def record() -> None:
        _replace("_generate", api, "generate", _generate(api.generate))

    if HISTORY_FORMAT not in _originals:
        _try(HISTORY_FORMAT, history)
    if STOP_REASON not in _originals:
        _try(STOP_REASON, stop_reason)
    if "_generate" not in _originals:
        _try("_generate", record)
    return installed()


def _is_hf(model: str) -> bool:
    return model.split("/", 1)[0] == "hf"


@hooks(
    name="hf_tool_calls",
    description="AIM Playground: tool calls of local hf models are read as the model wrote them.",
)
class HFToolCalls(Hooks):
    """Installs the workarounds when a task with an ``hf/`` model starts.

    `resolve_model` does this for the runs AIM Playground starts itself. This hook covers a task
    started any other way in an environment where AIM Playground is installed (``inspect eval
    aim_playground/<name>``, `inspect_ai.eval` from Python, tasks from other packages). Off when
    ``AIM_HF_RAW=1`` is set.
    """

    def enabled(self) -> bool:
        """Off when ``AIM_HF_RAW=1`` asks for Inspect's provider as it is."""
        return os.environ.get(HF_RAW_ENV) != "1"

    async def on_task_start(self, data: TaskStart) -> None:
        """Patch the provider if the task's model, or a role's model, is an ``hf/`` model."""
        names = [data.spec.model]
        for bound in (data.spec.model_roles or {}).values():
            names += [config.model for config in (bound if isinstance(bound, list) else [bound])]
        if any(_is_hf(name) for name in names):
            install()


def log_workarounds(metadata: Sequence[Any]) -> list[str]:
    """The workarounds in force for every one of some ``hf`` calls, from their output metadata.

    Args:
        metadata: `ModelOutput.metadata` of each call (None or a mapping).

    Returns:
        Sorted names that every call recorded; empty when a call recorded none (a log written
        before the workarounds existed, or with ``AIM_HF_RAW=1``), or without calls.

    Examples:
        >>> log_workarounds([{"aim_hf_workarounds": ["empty_arguments", "stop_reason"]},
        ...                  {"aim_hf_workarounds": ["stop_reason"]}])
        ['stop_reason']
        >>> log_workarounds([{"aim_hf_workarounds": ["stop_reason"]}, None])
        []
    """
    common: set[str] | None = None
    for item in metadata:
        names = (
            cast("dict[str, Any]", item).get(WORKAROUNDS_KEY) if isinstance(item, dict) else None
        )
        seen = {str(n) for n in names} if isinstance(names, list) else set[str]()
        common = seen if common is None else common & seen
    return sorted(common or ())

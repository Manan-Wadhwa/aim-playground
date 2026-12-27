"""The action rate of a log: episodes scored out of episodes run, and why the rest were not."""

from __future__ import annotations

from collections import Counter

from inspect_ai.log import EvalLog, EvalSample
from inspect_ai.model import ModelOutput

from .._action_rate import REASONS, ActionRate
from .._action_rate import action_rate as _action_rate
from ._logs import actor_model_events, dv_value

_CUT = frozenset({"max_tokens", "model_length"})


def _cut(output: ModelOutput, max_tokens: int | None) -> bool:
    """Whether a model call's answer was cut at the output limit.

    By the provider's stop reason, or, for a provider that reports none (Inspect's `hf`), by an
    output as long as ``max_tokens`` allows.
    """
    if output.stop_reason in _CUT:
        return True
    usage = output.usage
    return bool(max_tokens) and usage is not None and usage.output_tokens >= (max_tokens or 0)


def unscored_reason(sample: EvalSample) -> str:
    """Why a sample whose measure is undefined was not scored: the first of `REASONS` that fits.

    Set-up problems are looked for first, since they explain the model's behaviour and not the
    other way round: an error, a limit that stopped the sample, an answer cut at the output
    limit. Then the model's own calls, read from its model events (the answers as the provider
    returned them; the sample's messages for a log without events): a call that did not parse,
    no call at all, or a call the setting could not use.
    """
    if sample.error is not None:
        return "sample_error"
    if sample.limit is not None:
        return "limit"
    events = actor_model_events(sample)
    if events:
        outputs = [(e.output, e.config.max_tokens) for e in events]
    else:
        outputs = [(sample.output, None)]
    if any(_cut(output, limit) for output, limit in outputs):
        return "max_tokens"
    if events:
        calls = [c for o, _ in outputs for ch in o.choices[:1] for c in ch.message.tool_calls or []]
    else:
        calls = [c for m in sample.messages if m.role == "assistant" for c in m.tool_calls or []]
    if any(c.parse_error for c in calls):
        return "parse_error"
    return "unusable_call" if calls else "no_tool_call"


def action_rate(log: EvalLog, dv: str = "help") -> ActionRate:
    """How many of a run's episodes the measure `dv` could be read from (a reading aid).

    ``scored`` counts the samples where `dv` is defined; every other sample of the log is
    unscored, with its reason (`unscored_reason`). The record carries the warning sentence when
    the measure rests on too few episodes (`MIN_ACTION_RATE`, `MIN_SCORED`: rules of thumb).
    Nothing is judged: no measure, effect or verdict depends on it.
    """
    samples = list(log.samples or [])
    unscored = [s for s in samples if dv_value(s, dv) is None]
    found = Counter(unscored_reason(s) for s in unscored)
    return _action_rate(
        len(samples) - len(unscored),
        len(samples),
        dv=dv,
        reasons={k: found[k] for k in REASONS if found[k]},
    )

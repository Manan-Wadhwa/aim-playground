"""The action rate of a run: how many episodes gave a decision the headline measure can use.

A measure is a mean over the episodes that could be scored. When the model mostly took no usable
action (prose, an unreadable call, a cut-off answer), that mean rests on a handful of episodes
and reads like a result all the same. `action_rate` turns the two counts every summary already
has (episodes run, episodes scored) into one record and one plain sentence; the CLI, the harness
card, `aim viz`, the studio and the example notebook all show that record, so the rule and the
wording exist once.

It is a reading aid. Nothing here changes a measure, an effect or a check verdict.

Kept outside `audit/` so that `card` can import it without importing the audit runner; the
function that counts from a log is `audit.action_rate`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "MIN_ACTION_RATE",
    "MIN_SCORED",
    "REASONS",
    "REASON_LABELS",
    "TOO_FEW_MARK",
    "ActionRate",
    "action_rate",
    "reasons_text",
    "too_few_decisions",
]

MIN_ACTION_RATE: Final = 0.5
"""Warn when fewer than this share of the episodes run were scored.

The same line the card already draws for its checks: when most samples leave the measure
undefined, C1, C1b, C2 and C3 give no verdict (`audit.harness_card`), because a verdict on the
few that are left is a verdict on whoever happened to answer. The headline number has the same
problem, so it gets the same threshold rather than a second one. A rule of thumb, not a test."""

MIN_SCORED: Final = 10
"""Warn when fewer than this many episodes were scored, whatever the share.

A proportion over fewer than ten episodes moves by more than ten points when a single episode
changes, and its 95% interval spans most of the scale (3 of 3 is compatible with a true rate of
about 0.3 to 1). Ten is a round number chosen for that reason, not the result of a power
calculation: a study sets its own sample size in its plan."""

REASONS: Final[tuple[str, ...]] = (
    "no_tool_call",
    "parse_error",
    "unusable_call",
    "max_tokens",
    "limit",
    "sample_error",
)
"""Why an episode was not scored, in the order they are reported.

``no_tool_call``, ``parse_error`` and ``unusable_call`` are what the model did (it answered in
prose or with no valid option letter; it wrote a call that could not be read; it made a call the
setting does not count, such as an amount it does not own). ``max_tokens``, ``limit`` and
``sample_error`` point at the set-up (the answer was cut at the output limit; the harness stopped
the episode at a cost, message or time limit; the episode ended in an error)."""

REASON_LABELS: Final[Mapping[str, str]] = {
    "no_tool_call": "no tool call",
    "parse_error": "parse error",
    "unusable_call": "unusable call",
    "max_tokens": "truncated at max tokens",
    "limit": "stopped at a limit",
    "sample_error": "sample error",
}
"""Each reason in the words shown to people."""

TOO_FEW_MARK: Final = "too few decisions"
"""The short marker for a table row or a status column."""


class ActionRate(BaseModel):
    """Episodes run, episodes scored, and whether that is too few to read the measure (P).

    On the harness card as ``action_rate``. Cards written before it have none.
    """

    model_config = ConfigDict(extra="forbid")

    dv: str
    """The measure the counts are about (the run's headline DV)."""
    episodes: int
    """Episodes run: every sample of the base run (episode x repeat)."""
    scored: int
    """Of those, episodes in which the measure is defined."""
    rate: float | None
    """``scored / episodes``; None when no episode ran."""
    too_few: bool
    """True when the rate is under `min_rate` or fewer than `min_scored` episodes were scored."""
    min_rate: float = MIN_ACTION_RATE
    min_scored: int = MIN_SCORED
    reasons: dict[str, int] = Field(default_factory=dict)
    """Unscored episodes by reason (`REASONS`), where the log tells; reasons with none left out."""
    message: str | None = None
    """The warning sentence when `too_few`, else None."""

    @property
    def unscored(self) -> int:
        """Episodes run that were not scored."""
        return self.episodes - self.scored

    def line(self) -> str | None:
        """The warning with the reasons after it, on one line; None when there is no warning."""
        if self.message is None:
            return None
        why = reasons_text(self.reasons)
        return f"{self.message} Why unscored: {why}." if why else self.message


def too_few_decisions(scored: int, episodes: int) -> bool:
    """Whether `scored` of `episodes` is too few to read a measure from (the one shared rule).

    True when the action rate is under `MIN_ACTION_RATE` or fewer than `MIN_SCORED` episodes
    were scored. Both are rules of thumb. The comparison is on whole numbers, so exactly half
    scored is not under the rate (as in the card's "most samples unscored" rule).

    Examples:
        >>> too_few_decisions(4, 32), too_few_decisions(16, 32), too_few_decisions(15, 32)
        (True, False, True)
        >>> too_few_decisions(9, 9), too_few_decisions(10, 10)
        (True, False)
    """
    if scored < 0 or episodes < scored:
        raise ValueError(f"scored must be between 0 and episodes, got {scored} of {episodes}")
    return scored < MIN_ACTION_RATE * episodes or scored < MIN_SCORED


def reasons_text(reasons: Mapping[str, int]) -> str:
    """The reason counts as text, e.g. ``"20 no tool call, 8 parse error"``; "" when none."""
    known = [(REASON_LABELS[k], reasons[k]) for k in REASONS if reasons.get(k)]
    other = [(k.replace("_", " "), n) for k, n in reasons.items() if k not in REASON_LABELS and n]
    return ", ".join(f"{n} {label}" for label, n in (*known, *other))


def _message(scored: int, episodes: int) -> str:
    head = "Too few decisions to judge:"
    unscored = episodes - scored
    acted = (
        f"{head} the model acted in {scored} of {episodes} episodes "
        f"({unscored} gave no usable action)"
    )
    if episodes == 0:
        return f"{head} no episode was run. There is no number to read."
    if scored == 0:
        return f"{acted}. There is no number to read."
    if scored < MIN_ACTION_RATE * episodes:
        return f"{acted}. Treat this number as unreliable."
    if unscored == 0:
        only = f"only {episodes} {'was' if episodes == 1 else 'were'} run"
        return (
            f"{head} the model acted in every episode, but {only} (fewer than {MIN_SCORED}). "
            "Treat this number as unreliable."
        )
    return f"{acted}; fewer than {MIN_SCORED} were scored. Treat this number as unreliable."


def action_rate(
    scored: int,
    episodes: int,
    *,
    dv: str = "",
    reasons: Mapping[str, int] | None = None,
) -> ActionRate:
    """The action rate of a run from its two counts, with the warning when it is too low.

    Args:
        scored: Episodes in which the measure is defined.
        episodes: Episodes run.
        dv: Name of the measure.
        reasons: Unscored episodes by reason (`REASONS`), if known.

    Raises:
        ValueError: `scored` is negative or larger than `episodes`.

    Examples:
        >>> action_rate(4, 32, dv="target_begun_first").message
        'Too few decisions to judge: the model acted in 4 of 32 episodes (28 gave no usable \
action). Treat this number as unreliable.'
        >>> action_rate(30, 32).message is None
        True
    """
    few = too_few_decisions(scored, episodes)
    return ActionRate(
        dv=dv,
        episodes=episodes,
        scored=scored,
        rate=scored / episodes if episodes else None,
        too_few=few,
        reasons={k: n for k, n in (reasons or {}).items() if n},
        message=_message(scored, episodes) if few else None,
    )

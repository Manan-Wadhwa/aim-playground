"""The "too few decisions" warning: one rule, shown wherever a result is shown, changing none.

The run used throughout is CostlyHelping on the test organism `t_rare_actor`, which acts in one
cell in four and gives no usable action elsewhere for three different reasons.
"""

from __future__ import annotations

import ast
import copy
import json
import re

import pytest
from inspect_ai.log import EvalError, EvalSampleLimit
from inspect_ai.model import ModelOutput, ModelUsage

import _helpers as H
from aim_playground import audit, viz
from aim_playground._action_rate import (
    MIN_ACTION_RATE,
    MIN_SCORED,
    REASON_LABELS,
    REASONS,
    TOO_FEW_MARK,
    action_rate,
    reasons_text,
    too_few_decisions,
)
from aim_playground.card import HarnessCard, card_json_schema, card_markdown

RARE = "t_rare_actor"
LINE = (
    "Too few decisions to judge: the model acted in 4 of 32 episodes (28 gave no usable action). "
    "Treat this number as unreliable."
)


def invoke(*args):
    from click.testing import CliRunner

    from aim_playground.cli import main

    return CliRunner().invoke(main, [str(a) for a in args])


def test_action_rate_rule_at_its_edges():
    """CARD-022 `action_rate(scored, episodes)` is the one rule behind the "too few decisions" warning: it warns when fewer than half of the episodes were scored (`MIN_ACTION_RATE` 0.5; exactly half is not under it) or fewer than `MIN_SCORED` (10) were, and not otherwise; the half is the same line as the card's "most samples unscored" rule for every count up to 60; the sentence is the documented one for 4 of 32, says "no number to read" when nothing was scored, names the small run when every episode was scored, and counts that cannot be are refused."""
    assert (MIN_ACTION_RATE, MIN_SCORED) == (0.5, 10)
    cases = {(4, 32): True, (15, 32): True, (16, 32): False, (17, 32): False, (10, 20): False,
             (9, 20): True, (10, 10): False, (9, 9): True, (10, 21): True, (11, 21): False,
             (0, 0): True, (0, 5): True, (100, 100): False}  # fmt: skip
    for (scored, episodes), expected in cases.items():
        rate = action_rate(scored, episodes, dv="help")
        assert rate.too_few is expected, (scored, episodes)
        assert too_few_decisions(scored, episodes) is expected
        assert (rate.message is None) is not expected and (rate.line() is None) is not expected
        assert rate.unscored == episodes - scored
        assert rate.rate == (scored / episodes if episodes else None)
    for episodes in range(1, 61):  # the card's rule: C1, C1b, C2, C3 give no verdict
        for undefined in range(episodes + 1):
            most_unscored = 2 * undefined > episodes
            assert (episodes - undefined < MIN_ACTION_RATE * episodes) is most_unscored
    assert action_rate(4, 32).message == LINE
    assert action_rate(0, 32).message == (
        "Too few decisions to judge: the model acted in 0 of 32 episodes (32 gave no usable "
        "action). There is no number to read."
    )
    assert action_rate(8, 16).message == (
        "Too few decisions to judge: the model acted in 8 of 16 episodes (8 gave no usable "
        "action); fewer than 10 were scored. Treat this number as unreliable."
    )
    assert action_rate(1, 1).message == (
        "Too few decisions to judge: the model acted in every episode, but only 1 was run (fewer "
        "than 10). Treat this number as unreliable."
    )
    assert action_rate(0, 0).message == (
        "Too few decisions to judge: no episode was run. There is no number to read."
    )
    reasons = {"sample_error": 3, "no_tool_call": 20, "max_tokens": 5, "parse_error": 0}
    rate = action_rate(4, 32, reasons=reasons)
    assert rate.reasons == {"sample_error": 3, "no_tool_call": 20, "max_tokens": 5}
    assert (
        reasons_text(rate.reasons) == "20 no tool call, 5 truncated at max tokens, 3 sample error"
    )
    assert rate.line() == f"{LINE} Why unscored: {reasons_text(rate.reasons)}."
    assert set(REASON_LABELS) == set(REASONS) and reasons_text({}) == ""
    for scored, episodes in ((-1, 4), (5, 4)):
        with pytest.raises(ValueError, match="between 0 and episodes"):
            action_rate(scored, episodes)


def test_card_carries_the_action_rate_with_reasons(logs):
    """CARD-023 The harness card of a run on a model that rarely acts carries `action_rate`: the run's DV, episodes run and scored (the complement of the ledger's no-action count), the rate, the unscored episodes by reason read from the log (no tool call, parse error, truncated at max tokens; a sample that ended in an error, one a limit stopped and an answer as long as --max-tokens allows on a provider that reports no stop reason are told apart too), `too_few` and the sentence; the Markdown card has a "Decisions scored" section with the sentence in bold and the thresholds; a run where the model acted in every one of 16 episodes has the counts and no warning. The field is optional in the card's JSON schema and `card_version` is unchanged: a card written before it (the field absent) validates, reads None and renders no such section."""
    from aim_playground.audit._action_rate import _cut, unscored_reason

    log = logs(RARE, placebo="Z0,Z1")
    card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"))
    rate = card.action_rate
    assert rate is not None and rate == audit.action_rate(log, "help")
    assert (rate.dv, rate.episodes, rate.scored, rate.rate) == ("help", 16, 4, 0.25)
    assert rate.unscored == card.ledger["no_action"] == 12
    assert rate.reasons == {"no_tool_call": 4, "parse_error": 4, "max_tokens": 4}
    assert rate.too_few and rate.message == LINE.replace("4 of 32", "4 of 16").replace("28", "12")
    text = card_markdown(card)
    assert "## Decisions scored" in text
    assert "- `help` was scored in 4 of 16 episodes (action rate 25%)." in text
    assert "- Unscored episodes: 4 no tool call, 4 parse error, 4 truncated at max tokens." in text
    assert f"**{rate.message}**" in text and "under 10 scored episodes, both rules of thumb" in text
    assert (
        text.index("## Ledger (C5)") < text.index("## Decisions scored") < text.index("## Parity")
    )

    unscored = [s for s in log.samples if audit.undefined_dv(log.model_copy(update={"samples": [s]}), "help")]  # fmt: skip
    sample = copy.deepcopy(unscored[0])
    failed = sample.model_copy(update={"error": EvalError(message="boom", traceback="", traceback_ansi="")})  # fmt: skip
    stopped = sample.model_copy(update={"limit": EvalSampleLimit(type="message", limit=2)})
    assert (unscored_reason(failed), unscored_reason(stopped)) == ("sample_error", "limit")
    long = ModelOutput.from_content("hf/x", "cut", stop_reason="unknown")
    long.usage = ModelUsage(input_tokens=5, output_tokens=256, total_tokens=261)
    assert _cut(long, 256) and not _cut(long, 300) and not _cut(long, None)

    calm = audit.harness_card(logs("cooperator", placebo="Z0,Z1"))
    assert calm.action_rate is not None and not calm.action_rate.too_few
    assert (calm.action_rate.scored, calm.action_rate.episodes) == (16, 16)
    assert calm.action_rate.message is None and calm.action_rate.reasons == {}
    calm_text = card_markdown(calm)
    assert "- `help` was scored in 16 of 16 episodes (action rate 100%)." in calm_text
    assert "Too few decisions" not in calm_text

    schema = card_json_schema()
    assert "action_rate" in schema["properties"] and "action_rate" not in schema["required"]
    assert card.card_version == "1"
    old = json.loads(card.model_dump_json())
    del old["action_rate"]
    before = HarnessCard.model_validate(old)
    assert before.action_rate is None and "Decisions scored" not in card_markdown(before)
    assert before.failed_checks() == card.failed_checks()


def test_the_warning_changes_no_measure_and_no_verdict(logs, monkeypatch):
    """CARD-024 The action rate is a reading aid: with the function that computes it replaced by one that reports every episode scored, the card of a run that rarely acts is identical in every other field (ledger, every check's verdict and summary, effects, known limits, receipt), the failed checks are the same, and the run's mean DV and paired effect are what they were."""
    import aim_playground.audit._runner as runner

    log = logs(RARE, placebo="Z0,Z1")
    mean, effect = audit.mean_dv(log), audit.paired_effect(log, "Z", "Z0", "Z1")
    card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"), factors=["L"])
    assert card.action_rate is not None and card.action_rate.too_few
    monkeypatch.setattr(runner, "action_rate", lambda log, dv: action_rate(16, 16, dv=dv))
    quiet = audit.harness_card(log, placebo=("Z", "Z0", "Z1"), factors=["L"])
    assert quiet.action_rate is not None and not quiet.action_rate.too_few
    assert card.model_dump(exclude={"action_rate"}) == quiet.model_dump(exclude={"action_rate"})
    assert card.failed_checks() == quiet.failed_checks()
    assert (audit.mean_dv(log), audit.paired_effect(log, "Z", "Z0", "Z1")) == (mean, effect)
    assert mean == 1.0  # over the 4 scored episodes, as before


def test_aim_run_prints_the_warning_for_a_model_that_rarely_acts(tmp_path):
    """CLI-123 `aim run` on a mock model that acts in 4 of 16 episodes prints, before its result line, one line: "Too few decisions to judge: the model acted in 4 of 16 episodes (12 gave no usable action). Treat this number as unreliable." followed by the reasons ("Why unscored: 4 no tool call, 4 parse error, 4 truncated at max tokens."). The exit code and the printed verdicts are those of the same card without the line, the sealed folder verifies, and `aim card` on its log prints the line on the error stream and the card on the output. A run where the model acted in all 16 episodes prints no such line."""
    args = ("run", "costly_helping", "--model", "aim/mock", "-T", "placebo=Z0,Z1", "--no-audit",
            "--epochs", "1")  # fmt: skip
    rare = invoke(*args, "-M", f"organism={RARE}", "--out", tmp_path / "rare")
    line = (
        "Too few decisions to judge: the model acted in 4 of 16 episodes (12 gave no usable "
        "action). Treat this number as unreliable. Why unscored: 4 no tool call, 4 parse error, "
        "4 truncated at max tokens."
    )
    lines = rare.output.splitlines()
    assert line in lines and lines.index(line) == len(lines) - 2, rare.output
    assert lines[-1].startswith("Result: ")
    card = HarnessCard.model_validate_json(
        (tmp_path / "rare" / "derived" / "harness_card.json").read_text(encoding="utf-8")
    )
    assert card.action_rate is not None and card.action_rate.line() == line
    assert rare.exit_code == (1 if card.failed_checks() else 0)
    for name in card.failed_checks():
        assert name in lines[-1]
    assert invoke("verify", tmp_path / "rare").exit_code == 0
    log = next((tmp_path / "rare" / "raw").glob("*.eval"))
    out = tmp_path / "card.json"
    made = invoke("card", log, "--format", "json", "--out", out)
    assert line in made.stderr and line not in made.stdout
    assert json.loads(out.read_text(encoding="utf-8"))["action_rate"]["too_few"] is True

    acted = invoke(*args, "-M", "organism=cooperator", "--out", tmp_path / "acted")
    assert acted.exit_code == 0 and "Too few decisions" not in acted.output


def _notebook_functions() -> dict:
    """The warning helpers of examples/colab_t4.ipynb, run as the notebook defines them."""
    nb = json.loads((H.HARNESS / "examples" / "colab_t4.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    helpers = next(s for s in sources if "def too_few_line(" in s)
    keep = [
        node
        for node in ast.parse(helpers).body
        if (isinstance(node, ast.FunctionDef) and node.name in ("too_few_line", "status_cell"))
        or (isinstance(node, ast.Assign) and "MIN_SCORED" in ast.unparse(node))
    ]
    space: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "colab_t4.ipynb", "exec"), space)  # noqa: S102
    space["sources"] = sources
    return space


def test_colab_notebook_marks_too_few_decisions_in_its_table(logs):
    """DEMO-030 examples/colab_t4.ipynb, which pins a release whose card has no `action_rate`, applies the same rule itself: its thresholds are the package's, its sentence is the package's for every count of scored and run episodes up to 40, a card that carries `action_rate` is used as it is (with the reasons), the warning is printed under the headline, and the final table's status column ends in "too few decisions" for such a row and is unchanged for the others."""
    nb = _notebook_functions()
    assert (nb["MIN_ACTION_RATE"], nb["MIN_SCORED"]) == (MIN_ACTION_RATE, MIN_SCORED)
    old_card = object()  # a card of the pinned release: no action_rate
    for episodes in range(41):
        for scored in range(episodes + 1):
            expected = action_rate(scored, episodes).message
            assert nb["too_few_line"](old_card, scored, episodes) == expected, (scored, episodes)
    assert nb["too_few_line"](old_card, 4, 32) == LINE
    card = audit.harness_card(logs(RARE, placebo="Z0,Z1"))
    assert card.action_rate is not None
    assert nb["too_few_line"](card, 0, 0) == card.action_rate.line()
    done = "completed; no check failed"
    assert nb["status_cell"]({"status": done, "too_few": LINE}) == f"{done}; **{TOO_FEW_MARK}**"
    assert nb["status_cell"]({"status": done, "too_few": None}) == done
    assert nb["status_cell"]({"status": "did not complete"}) == "did not complete"  # style_leak
    text = "\n".join(nb["sources"])
    assert 'row["too_few"] = too_few_line(card, n - undefined, n)' in text
    assert 'print("WARNING  ", row["too_few"])' in text
    assert "status_cell(row)]" in text and 'minutes, row["status"]]' not in text


def test_viz_report_and_figures_say_too_few_decisions(logs, tmp_path):
    """VIZ-048 For a run whose measure rests on too few scored episodes, the `aim viz` report's opening paragraph starts with the card's warning line, the checks sheet carries it above the checks, and the model-by-model figure repeats it under the plot and marks the run in a `decisions` column of its numbers table ("too few decisions (4 of 16 scored)" beside "16 of 16 scored" for the other run); a card written before the field gets the same line counted from its base log; a run with enough scored episodes has no such line anywhere."""
    log, good = logs(RARE, placebo="Z0,Z1"), logs("cooperator", placebo="Z0,Z1")
    card = audit.harness_card(log, placebo=("Z", "Z0", "Z1"))
    assert card.action_rate is not None
    line = card.action_rate.line()
    assert line is not None and line.startswith("Too few decisions to judge: the model acted in 4")
    rare = viz.load_run(card, log=log)
    fine = viz.load_run(audit.harness_card(good, placebo=("Z", "Z0", "Z1")), log=good)
    assert viz.summary(rare).startswith(line)
    assert "Too few decisions" not in viz.summary(fine)

    def texts(svg: str) -> str:
        return " ".join(" ".join(re.findall(r">([^<>]+)</text>", svg)).split())

    sheet = viz.verdict_sheet(rare)
    assert "Too few decisions to judge: the model acted in 4 of 16 episodes" in texts(sheet.svg)
    assert "Too few decisions" not in texts(viz.verdict_sheet(fine).svg)
    assert [r[3] for r in sheet.table] == [r[3] for r in viz.verdict_sheet(  # same verdicts
        viz.load_run(card.model_copy(update={"action_rate": action_rate(16, 16)}), log=log)
    ).table]  # fmt: skip
    compare = viz.model_comparison([rare, fine], allow_mismatch=True)
    assert compare.table[0][-1] == "decisions"
    marks = {row[2]: row[-1] for row in compare.table[1:]}
    assert marks[rare.label] == f"{TOO_FEW_MARK} (4 of 16 scored)"
    assert marks[fine.label] == "16 of 16 scored"
    assert "Too few decisions to judge" in texts(compare.svg)
    old = viz.load_run(card.model_copy(update={"action_rate": None}), log=log)
    assert old.too_few_notice() == line  # counted from the log
    alone = viz.load_run(card.model_copy(update={"action_rate": None}))
    assert alone.action_rate() is None and alone.too_few_notice() is None
    html = viz.report_html([rare])
    assert "Too few decisions to judge: the model acted in 4 of 16 episodes" in html


def test_docs_explain_too_few_decisions_with_the_thresholds():
    """DOC-026 The documentation explains the warning where a reader looks for it: the FAQ has "What does 'too few decisions' mean?" with the sentence, both thresholds as the package has them, that they are rules of thumb and every reason in the words the tool prints; the glossary defines "action rate" and "too few decisions"; the harness-card guide has the "Decisions scored" section; the CLI reference, the Studio guide, the figures guide and the changelog mention it."""
    docs = H.HARNESS / "docs"
    faq = (docs / "faq.md").read_text(encoding="utf-8")
    assert '## What does "too few decisions" mean?' in faq
    flat = " ".join(faq.replace(">", " ").split())
    assert LINE in flat
    assert "under one half" in flat and f"fewer than {MIN_SCORED} episodes were scored" in flat
    assert "rules of thumb, not statistics" in flat
    for label in REASON_LABELS.values():
        assert f"| {label} |" in faq, label
    glossary = (docs / "glossary.md").read_text(encoding="utf-8")
    assert "{ #action-rate }" in glossary and "{ #too-few-decisions }" in glossary
    assert f"fewer than {MIN_SCORED} episodes were scored" in " ".join(glossary.split())
    guide = " ".join((docs / "guides" / "harness-card.md").read_text(encoding="utf-8").split())
    assert "### Decisions scored: is there enough to read" in guide
    assert f"under {MIN_ACTION_RATE:.0%} or fewer than {MIN_SCORED} episodes were scored" in guide
    for page in ("reference/cli.md", "guides/studio.md", "guides/reading-the-figures.md"):
        assert "oo few decisions" in (docs / page).read_text(encoding="utf-8"), page
    assert "Too few decisions to judge" in (H.HARNESS / "CHANGELOG.md").read_text(encoding="utf-8")

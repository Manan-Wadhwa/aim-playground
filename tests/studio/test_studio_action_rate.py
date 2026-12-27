"""`aim studio` and the "too few decisions" warning: what the API gives the screens (fast tier).

The banner itself is checked in a browser by STUDIO-107 (tests/studio/test_studio_browser.py).
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

import pytest
from _studio import make_studio, rare_actor_runs

from aim_playground.card import HarnessCard

STATIC = Path(__file__).resolve().parents[2] / "src" / "aim_playground" / "studio" / "static"


@pytest.fixture(scope="module")
def rare_runs(tmp_path_factory) -> Path:
    """Sealed CostlyHelping runs on `t_rare_actor` (acts in 4 of 16) and on `cooperator`."""
    return rare_actor_runs(tmp_path_factory.mktemp("studio-rare") / "runs")


def test_runs_api_carries_the_too_few_decisions_warning(rare_runs, tmp_path):
    """STUDIO-106 The studio's run list, run detail and comparison carry the card's `action_rate` for every behavioural run: for a run where the model acted in 4 of 16 episodes, `too_few` with the card's sentence, the counts and the reasons in words ("4 no tool call, 4 parse error, 4 truncated at max tokens"); for a run where it acted in all 16, the counts and no warning; for a card written before the field, None, with the run still listed and its checks read. The verdicts the API reports are the card's own either way. The screens draw it from that one record: a banner on the Results card with a note role and a label that names it a warning, a marker in the Home row and in Compare, styled from the warning token of both themes."""
    root = tmp_path / "runs"
    shutil.copytree(rare_runs, root)
    rare, calm = "20261226T100000Z-costly-rare-actor", "20261226T090000Z-costly-cooperator"
    old = "20261226T080000Z-costly-old-card"
    shutil.copytree(root / rare, root / old)
    card_file = root / old / "derived" / "harness_card.json"
    data = json.loads(card_file.read_text(encoding="utf-8"))
    del data["action_rate"]  # as a release before the field wrote it
    card_file.write_text(json.dumps(data), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client, _ = make_studio(tmp_path / "ws", root)

    runs = {r["run_id"]: r for r in client.get("/api/runs").json()["runs"]}
    assert set(runs) == {rare, calm, old}
    card = HarnessCard.model_validate_json(
        (root / rare / "derived" / "harness_card.json").read_text(encoding="utf-8")
    )
    assert card.action_rate is not None
    rate = runs[rare]["action_rate"]
    assert rate["too_few"] is True and (rate["scored"], rate["episodes"]) == (4, 16)
    assert rate["unscored"] == 12 and rate["rate"] == 0.25 and rate["dv"] == "help"
    assert (
        rate["message"]
        == card.action_rate.message
        == (
            "Too few decisions to judge: the model acted in 4 of 16 episodes (12 gave no usable "
            "action). Treat this number as unreliable."
        )
    )
    assert rate["reasons_text"] == "4 no tool call, 4 parse error, 4 truncated at max tokens"
    assert (rate["min_rate"], rate["min_scored"]) == (0.5, 10)
    quiet = runs[calm]["action_rate"]
    assert quiet["too_few"] is False and quiet["message"] is None
    assert (quiet["scored"], quiet["episodes"], quiet["reasons_text"]) == (16, 16, "")
    assert runs[old]["action_rate"] is None and runs[old]["has_card"] is True
    assert runs[old]["failed_checks"] == runs[rare]["failed_checks"] == card.failed_checks()
    assert runs[old]["no_verdict_checks"] == runs[rare]["no_verdict_checks"]

    detail = client.get(f"/api/runs/{rare}").json()
    assert detail["action_rate"] == rate
    assert detail["card"]["action_rate"]["message"] == rate["message"]
    assert "## Decisions scored" in detail["card_markdown"]
    before = client.get(f"/api/runs/{old}").json()
    assert before["action_rate"] is None and before["card"]["action_rate"] is None
    assert "Decisions scored" not in before["card_markdown"]
    compared = client.get(f"/api/compare?ids={rare},{calm}").json()
    assert [r["action_rate"]["too_few"] for r in compared["runs"]] == [True, False]
    assert (
        compared["runs"][0]["verdicts"]
        == client.get(f"/api/compare?ids={old},{calm}").json()["runs"][0]["verdicts"]
    )

    ui = (STATIC / "js" / "ui.js").read_text(encoding="utf-8")
    assert "export function tooFewNotice(rate)" in ui and "export function tooFewTag(rate)" in ui
    assert 'box.setAttribute("role", "note")' in ui
    assert 'box.setAttribute("aria-label", "Warning: too few decisions to judge")' in ui
    results = (STATIC / "js" / "screens" / "results.js").read_text(encoding="utf-8")
    assert "tooFewNotice(detail.action_rate)" in results and "decisions scored" in results
    home = (STATIC / "js" / "screens" / "home.js").read_text(encoding="utf-8")
    assert "tooFewTag(run.action_rate)" in home
    css = (STATIC / "css" / "studio.css").read_text(encoding="utf-8")
    assert (
        ".notice.too-few {" in css and ".notice.warn { border-color: var(--state-warning); }" in css
    )

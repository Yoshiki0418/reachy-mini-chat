"""シナリオ評価フレームワーク（#56）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from reachy_front.harness.scenarios import (
    NOW,
    ScenarioError,
    format_failures,
    load_scenarios,
    parse_scenario,
    run_all,
    run_scenario,
)
from reachy_front.social.types import FloorOutcome, Utterance
from reachy_front.world import WorldState

FULL = {
    "name": "full",
    "description": "全部入り",
    "world": {
        "people": [{"track": 1, "person": "alice", "eye_contact_for": 3.0, "x": 0.4}, {"track": 2}],
        "robot": {"speaking": True, "speaking_for": 2.0, "spoke_end_ago": 30},
        "conversation": {"robot_question_ago": 5, "doa_deg": 20, "active_turn": True},
    },
    "utterance": {
        "text": "リーチ",
        "duration_s": 1.5,
        "eye_contact_ratio": 0.4,
        "speaker_track": 1,
    },
    "expect": {"decision": "respond", "reasons": ["name_called"], "not_reasons": ["x"]},
}


def always(decision: str, *reasons: str):
    def decide(_w: WorldState, _u: Utterance) -> FloorOutcome:
        return FloorOutcome(decision, reasons)  # pyright: ignore[reportArgumentType]

    return decide


# ---------------------------------------------------------------- 読み込み


def test_parse_builds_world_with_relative_times():
    sc = parse_scenario(FULL)
    w = sc.world
    assert w.ts == NOW and w.people_count == 2
    t1 = w.track(1)
    assert t1 and t1.person_id == "alice" and t1.cx == 0.4
    assert t1.eye_contact and t1.eye_contact_duration(NOW) == pytest.approx(3.0)
    t2 = w.track(2)
    assert t2 and not t2.eye_contact
    assert w.robot.speaking and w.robot.speaking_since == NOW - 2.0
    assert w.robot.last_spoke_end == NOW - 30
    assert w.conversation.last_robot_question == NOW - 5
    assert w.conversation.doa_deg == 20 and w.conversation.active_turn_id is not None
    assert sc.utterance == Utterance("リーチ", 1.5, 0.4, None, 1, False)
    assert (sc.decision, sc.reasons, sc.not_reasons) == ("respond", ("name_called",), ("x",))


def test_defaults_for_a_minimal_scenario():
    sc = parse_scenario(
        {"name": "m", "utterance": {"text": "こんにちは"}, "expect": {"decision": "ignore"}}
    )
    assert sc.world.people_count == 0 and not sc.world.robot.speaking
    assert sc.world.conversation.last_robot_question is None
    assert sc.utterance.duration_s == 2.0 and sc.utterance.eye_contact_ratio == 0.0


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"nmae": "x"}, "未知のキー"),
        ({"name": ""}, "name が必要"),
        ({"expect": {"decision": "maybe"}}, "expect.decision"),
        ({"expect": {"decision": "ignore", "reason": ["x"]}}, "未知のキー"),
        ({"utterance": {"txt": "a"}}, "未知のキー"),
        ({"utterance": {"duration_s": 1}}, "utterance.text"),
        ({"world": {"people": [{"trak": 1}]}}, "未知のキー"),
        ({"world": {"people": "x"}}, "リスト"),
        ({"world": {"robot": {"speeking": True}}}, "未知のキー"),
        ({"world": {"conversation": {"question_ago": 1}}}, "未知のキー"),
    ],
)
def test_typos_and_bad_values_are_errors(patch, msg):
    base = {"name": "x", "utterance": {"text": "a"}, "expect": {"decision": "ignore"}}
    with pytest.raises(ScenarioError, match=msg):
        parse_scenario({**base, **patch})


def test_load_directory_multi_document_and_order(tmp_path: Path):
    (tmp_path / "b.yaml").write_text("name: b1\nutterance: {text: x}\nexpect: {decision: ignore}\n")
    (tmp_path / "a.yaml").write_text(
        "name: a1\nutterance: {text: x}\nexpect: {decision: ignore}\n"
        "---\nname: a2\nutterance: {text: y}\nexpect: {decision: respond}\n"
    )
    (tmp_path / "note.txt").write_text("not yaml scenario")
    assert [s.name for s in load_scenarios(tmp_path)] == ["a1", "a2", "b1"]


def test_duplicate_names_are_rejected(tmp_path: Path):
    doc = "name: dup\nutterance: {text: x}\nexpect: {decision: ignore}\n"
    (tmp_path / "a.yaml").write_text(doc)
    (tmp_path / "b.yaml").write_text(doc)
    with pytest.raises(ScenarioError, match="重複"):
        load_scenarios(tmp_path)


def test_non_mapping_document_is_an_error(tmp_path: Path):
    (tmp_path / "a.yaml").write_text("- just\n- a list\n")
    with pytest.raises(ScenarioError, match="辞書"):
        load_scenarios(tmp_path)


def test_empty_directory_gives_no_scenarios(tmp_path: Path):
    assert load_scenarios(tmp_path) == []


# ---------------------------------------------------------------- 実行


def test_run_passes_when_decision_and_reasons_match():
    sc = parse_scenario(FULL)
    r = run_scenario(sc, always("respond", "name_called", "other"))
    assert r.ok and r.failures == []


def test_run_reports_each_kind_of_failure():
    sc = parse_scenario(FULL)
    r = run_scenario(sc, always("ignore", "x"))
    assert not r.ok
    text = " / ".join(r.failures)
    assert "期待 respond / 実際 ignore" in text
    assert "'name_called' がない" in text
    assert "'x' があってはいけない" in text


def test_decider_receives_the_scenario_inputs():
    seen: list[tuple[WorldState, Utterance]] = []

    def decide(w: WorldState, u: Utterance) -> FloorOutcome:
        seen.append((w, u))
        return FloorOutcome("respond", ("name_called",))

    sc = parse_scenario(FULL)
    run_scenario(sc, decide)
    assert seen == [(sc.world, sc.utterance)]


def test_format_failures_lists_only_failed_scenarios():
    good = parse_scenario(
        {"name": "good", "utterance": {"text": "a"}, "expect": {"decision": "ignore"}}
    )
    bad = parse_scenario(
        {"name": "bad", "utterance": {"text": "a"}, "expect": {"decision": "respond"}}
    )
    results = run_all([good, bad], always("ignore"))
    out = format_failures(results)
    assert "bad" in out and "good" not in out and out.count("\n") == 0

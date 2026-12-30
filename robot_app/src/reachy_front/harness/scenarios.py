"""シナリオ評価（#56）。判断層を YAML のシナリオで、決定的に検証する。

1 つのシナリオ = 「World のスナップショット」＋「発話」＋「期待する判定」。時刻は ``now`` からの
相対秒（``…_ago``・``…_for``）で書く。未知のキーはエラーにする（綴りの間違いで検査が素通りしない）。

```yaml
name: name-call-with-two-people
description: 二人いても、名前を呼ばれたら応える
world:
  people:
    - {track: 1, eye_contact_for: 0.0}
    - {track: 2}
  robot: {speaking: false, spoke_end_ago: 30}
  conversation: {robot_question_ago: 5, doa_deg: 20}
utterance: {text: "リーチ、こんにちは", duration_s: 2.0, eye_contact_ratio: 0.1}
expect: {decision: respond, reasons: [name_called]}
```
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..social.types import Decider, FloorOutcome, Utterance
from ..world.state import ConversationState, RobotState, TrackState, WorldState

NOW = 1000.0
DECISIONS = ("respond", "backchannel", "ignore")

_TOP = {"name", "description", "world", "utterance", "expect"}
_WORLD = {"people", "robot", "conversation"}
_PERSON = {"track", "person", "eye_contact_for", "stay_for", "x", "width"}
_ROBOT = {"speaking", "speaking_for", "spoke_end_ago", "barge_in_ago", "server_connected"}
_CONV = {
    "robot_question_ago",
    "question_spoken_ago",
    "last_turn_end_ago",
    "last_speech_end_ago",
    "last_proactive_ago",
    "last_proactive_person",
    "awaiting_response_ago",
    "proactive_ago",
    "doa_deg",
    "active_turn",
    "user_speaking",
}
_UTT = {"text", "duration_s", "eye_contact_ratio", "doa_deg", "speaker_track", "peer_conversation"}
_EXPECT = {"decision", "reasons", "not_reasons"}


class ScenarioError(ValueError):
    pass


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    world: WorldState
    utterance: Utterance
    decision: str
    reasons: tuple[str, ...] = ()
    not_reasons: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class ScenarioResult:
    scenario: Scenario
    outcome: FloorOutcome
    failures: list[str] = field(default_factory=list[str])

    @property
    def ok(self) -> bool:
        return not self.failures


# ---------------------------------------------------------------- 読み込み


def _check_keys(d: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ScenarioError(
            f"{where}: 未知のキー {sorted(unknown)}（使えるのは {sorted(allowed)}）"
        )


def _section(d: Mapping[str, Any], key: str, allowed: set[str], where: str) -> dict[str, Any]:
    raw = d.get(key) or {}
    if not isinstance(raw, dict):
        raise ScenarioError(f"{where}: {key} は辞書で書く")
    _check_keys(raw, allowed, f"{where}.{key}")  # pyright: ignore[reportUnknownArgumentType]
    return raw  # pyright: ignore[reportUnknownVariableType]


def _ago(now: float, v: Any) -> float | None:
    return None if v is None else now - float(v)


def _proactive_at(conv: Mapping[str, Any]) -> tuple[tuple[str, float], ...]:
    """``last_proactive_ago`` と ``last_proactive_person`` から、人ごとの最終発話時刻を作る。"""
    person = conv.get("last_proactive_person")
    ago = conv.get("last_proactive_ago")
    extra = conv.get("proactive_ago") or {}
    out = {str(k): NOW - float(v) for k, v in extra.items()}
    if person is not None and ago is not None:
        out[str(person)] = NOW - float(ago)
    return tuple(out.items())


def build_world(data: Mapping[str, Any], where: str) -> WorldState:
    world = _section(data, "world", _WORLD, where)
    people = world.get("people") or []
    if not isinstance(people, list):
        raise ScenarioError(f"{where}: world.people はリストで書く")
    tracks: list[TrackState] = []
    for i, p in enumerate(people):  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        if not isinstance(p, dict):
            raise ScenarioError(f"{where}: world.people[{i}] は辞書で書く")
        _check_keys(p, _PERSON, f"{where}.world.people[{i}]")  # pyright: ignore[reportUnknownArgumentType]
        eye = p.get("eye_contact_for")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        tracks.append(
            TrackState(
                track_id=int(p["track"]),  # pyright: ignore[reportUnknownArgumentType]
                status="present",
                person_id=p.get("person"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                cx=float(p.get("x", 0.5)),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                width_frac=float(p.get("width", 0.3)),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                last_seen=NOW,
                entered_at=NOW - float(p.get("stay_for", 60)),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                eye_contact=eye is not None,
                eye_contact_since=_ago(NOW, eye),
            )
        )
    robot = _section(world, "robot", _ROBOT, f"{where}.world")
    conv = _section(world, "conversation", _CONV, f"{where}.world")
    state = WorldState(
        ts=NOW,
        tracks=tuple(tracks),
        robot=RobotState(
            speaking=bool(robot.get("speaking", False)),
            speaking_since=_ago(NOW, robot.get("speaking_for")),
            last_spoke_end=_ago(NOW, robot.get("spoke_end_ago")),
            last_barge_in=_ago(NOW, robot.get("barge_in_ago")),
            server_connected=bool(robot.get("server_connected", True)),
        ),
        conversation=ConversationState(
            last_robot_question=_ago(NOW, conv.get("robot_question_ago")),
            last_question_spoken_end=_ago(NOW, conv.get("question_spoken_ago")),
            last_turn_ended=_ago(NOW, conv.get("last_turn_end_ago")),
            last_speech_ended=_ago(NOW, conv.get("last_speech_end_ago")),
            last_proactive=_ago(NOW, conv.get("last_proactive_ago")),
            last_proactive_person_id=conv.get("last_proactive_person"),
            proactive_at=_proactive_at(conv),
            doa_deg=conv.get("doa_deg"),
            active_turn_id="t" if conv.get("active_turn") else None,
            awaiting_response_since=_ago(NOW, conv.get("awaiting_response_ago")),
            user_speaking=bool(conv.get("user_speaking", False)),
        ),
    )

    return state


def parse_scenario(data: Mapping[str, Any], source: str = "") -> Scenario:
    where = source or str(data.get("name", "?"))
    _check_keys(data, _TOP, where)
    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ScenarioError(f"{where}: name が必要")

    state = build_world(data, where)

    u = _section(data, "utterance", _UTT, where)
    if not isinstance(u.get("text"), str):
        raise ScenarioError(f"{where}: utterance.text が必要")
    utt = Utterance(
        text=u["text"],
        duration_s=float(u.get("duration_s", 2.0)),
        eye_contact_ratio=float(u.get("eye_contact_ratio", 0.0)),
        doa_deg=u.get("doa_deg"),
        speaker_track_id=u.get("speaker_track"),
        peer_conversation=bool(u.get("peer_conversation", False)),
    )

    ex = _section(data, "expect", _EXPECT, where)
    if ex.get("decision") not in DECISIONS:
        raise ScenarioError(f"{where}: expect.decision は {DECISIONS} のどれか")
    return Scenario(
        name=name,
        description=str(data.get("description", "")),
        world=state,
        utterance=utt,
        decision=ex["decision"],
        reasons=tuple(ex.get("reasons") or ()),
        not_reasons=tuple(ex.get("not_reasons") or ()),
        source=source,
    )


def load_scenarios(directory: str | Path) -> list[Scenario]:
    """``*.yaml`` を名前順に読む。1 ファイルに複数のシナリオを書いてもよい（``---`` 区切り）。"""
    import yaml  # 評価のときだけ必要（ロボットの実行には入れない）

    out: list[Scenario] = []
    seen: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        for i, doc in enumerate(yaml.safe_load_all(path.read_text(encoding="utf-8"))):  # pyright: ignore[reportUnknownMemberType]
            if doc is None:
                continue
            src = f"{path.name}#{i}"
            if not isinstance(doc, dict):
                raise ScenarioError(f"{src}: シナリオは辞書で書く")
            sc = parse_scenario(doc, src)  # pyright: ignore[reportUnknownArgumentType]
            if sc.name in seen:
                raise ScenarioError(f"{src}: 名前 {sc.name!r} が {seen[sc.name]} と重複")
            seen[sc.name] = src
            out.append(sc)
    return out


# ---------------------------------------------------------------- 実行


def run_scenario(sc: Scenario, decide: Decider) -> ScenarioResult:
    outcome = decide(sc.world, sc.utterance)
    failures: list[str] = []
    if outcome.decision != sc.decision:
        failures.append(f"判定が違う: 期待 {sc.decision} / 実際 {outcome.decision}")
    for r in sc.reasons:
        if r not in outcome.reasons:
            failures.append(f"理由 {r!r} がない（実際: {list(outcome.reasons)}）")
    for r in sc.not_reasons:
        if r in outcome.reasons:
            failures.append(f"理由 {r!r} があってはいけない（実際: {list(outcome.reasons)}）")
    return ScenarioResult(sc, outcome, failures)


def run_all(scenarios: Iterable[Scenario], decide: Decider) -> list[ScenarioResult]:
    return [run_scenario(s, decide) for s in scenarios]


def format_failures(results: Iterable[ScenarioResult]) -> str:
    lines: list[str] = []
    for r in results:
        if not r.ok:
            lines.append(f"- {r.scenario.name} ({r.scenario.source}): " + " / ".join(r.failures))
    return "\n".join(lines)


__all__ = [
    "NOW",
    "Scenario",
    "ScenarioError",
    "ScenarioResult",
    "format_failures",
    "load_scenarios",
    "parse_scenario",
    "run_all",
    "run_scenario",
]

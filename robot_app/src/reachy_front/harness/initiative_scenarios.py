"""自発発話（InitiativePolicy）のシナリオ評価（#59）。形式は :mod:`.scenarios` と同じ考え方。

```yaml
name: greet-regular-first-time-today
world:
  people: [{track: 1, person: alice}]
trigger:
  kind: enter            # enter / gaze / leave
  track: 1
  person: {id: alice, familiarity: regular, greeted_today: false}
expect: {kind: greet, strategy: "greet:regular"}   # 声をかけないなら kind: none と、理由 reasons
```
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..social.initiative import InitiativeOutcome, PersonInfo, Trigger
from ..social.initiative import decide as decide_initiative
from ..world.state import WorldState
from .scenarios import ScenarioError, build_world

_TOP = {"name", "description", "world", "trigger", "expect"}
_TRIGGER = {"kind", "track", "person", "peer_conversation", "engaged_this_gaze"}
_PERSON = {"id", "familiarity", "greeted_today"}
_EXPECT = {"kind", "strategy", "reasons", "not_reasons"}
_KINDS = ("greet", "engage", "see_off", "none")
_FAMILIARITY = ("first_time", "new", "daily", "regular", "long_absence", "returning_today")


@dataclass(frozen=True)
class InitiativeScenario:
    name: str
    description: str
    world: WorldState
    trigger: Trigger
    kind: str
    strategy: str | None = None
    reasons: tuple[str, ...] = ()
    not_reasons: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class InitiativeResult:
    scenario: InitiativeScenario
    outcome: InitiativeOutcome
    failures: list[str] = field(default_factory=list[str])

    @property
    def ok(self) -> bool:
        return not self.failures


def _keys(d: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ScenarioError(
            f"{where}: 未知のキー {sorted(unknown)}（使えるのは {sorted(allowed)}）"
        )


def parse_initiative_scenario(data: Mapping[str, Any], source: str = "") -> InitiativeScenario:
    where = source or str(data.get("name", "?"))
    _keys(data, _TOP, where)
    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ScenarioError(f"{where}: name が必要")
    world = build_world(data, where)

    tr = data.get("trigger")
    if not isinstance(tr, dict):
        raise ScenarioError(f"{where}: trigger が必要")
    _keys(tr, _TRIGGER, f"{where}.trigger")  # pyright: ignore[reportUnknownArgumentType]
    kind = tr.get("kind")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if kind not in ("enter", "gaze", "leave"):
        raise ScenarioError(f"{where}: trigger.kind は enter / gaze / leave")
    person: PersonInfo | None = None
    praw = tr.get("person")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    if praw is not None:
        if not isinstance(praw, dict):
            raise ScenarioError(f"{where}: trigger.person は辞書で書く")
        _keys(praw, _PERSON, f"{where}.trigger.person")  # pyright: ignore[reportUnknownArgumentType]
        if praw.get("familiarity") not in _FAMILIARITY:  # pyright: ignore[reportUnknownMemberType]
            raise ScenarioError(f"{where}: familiarity は {_FAMILIARITY} のどれか")
        person = PersonInfo(
            str(praw["id"]),  # pyright: ignore[reportUnknownArgumentType]
            praw["familiarity"],  # pyright: ignore[reportUnknownArgumentType]
            bool(praw.get("greeted_today", False)),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        )
    track_id = tr.get("track")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    track = world.track(int(track_id)) if track_id is not None else None  # pyright: ignore[reportUnknownArgumentType]
    if track_id is not None and track is None:
        raise ScenarioError(f"{where}: trigger.track {track_id} が world.people にいない")
    trigger = Trigger(
        kind,
        track,
        person,
        bool(tr.get("peer_conversation", False)),
        bool(tr.get("engaged_this_gaze", False)),
    )  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]

    ex = data.get("expect")
    if not isinstance(ex, dict):
        raise ScenarioError(f"{where}: expect が必要")
    _keys(ex, _EXPECT, f"{where}.expect")  # pyright: ignore[reportUnknownArgumentType]
    if ex.get("kind") not in _KINDS:  # pyright: ignore[reportUnknownMemberType]
        raise ScenarioError(f"{where}: expect.kind は {_KINDS} のどれか")
    return InitiativeScenario(
        name=name,
        description=str(data.get("description", "")),
        world=world,
        trigger=trigger,
        kind=ex["kind"],  # pyright: ignore[reportUnknownArgumentType]
        strategy=ex.get("strategy"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        reasons=tuple(ex.get("reasons") or ()),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        not_reasons=tuple(ex.get("not_reasons") or ()),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        source=source,
    )


def load_initiative_scenarios(directory: str | Path) -> list[InitiativeScenario]:
    import yaml

    out: list[InitiativeScenario] = []
    seen: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        for i, doc in enumerate(yaml.safe_load_all(path.read_text(encoding="utf-8"))):  # pyright: ignore[reportUnknownMemberType]
            if doc is None:
                continue
            src = f"{path.name}#{i}"
            if not isinstance(doc, dict):
                raise ScenarioError(f"{src}: シナリオは辞書で書く")
            sc = parse_initiative_scenario(doc, src)  # pyright: ignore[reportUnknownArgumentType]
            if sc.name in seen:
                raise ScenarioError(f"{src}: 名前 {sc.name!r} が {seen[sc.name]} と重複")
            seen[sc.name] = src
            out.append(sc)
    return out


def run_initiative_scenario(sc: InitiativeScenario, settings: Any = None) -> InitiativeResult:
    outcome = decide_initiative(sc.world, sc.trigger, settings=settings)
    failures: list[str] = []
    got = outcome.kind or "none"
    if got != sc.kind:
        failures.append(f"判定が違う: 期待 {sc.kind} / 実際 {got}（理由 {list(outcome.reasons)}）")
    if sc.strategy is not None and outcome.strategy != sc.strategy:
        failures.append(f"戦略が違う: 期待 {sc.strategy!r} / 実際 {outcome.strategy!r}")
    for r in sc.reasons:
        if r not in outcome.reasons:
            failures.append(f"理由 {r!r} がない（実際: {list(outcome.reasons)}）")
    for r in sc.not_reasons:
        if r in outcome.reasons:
            failures.append(f"理由 {r!r} があってはいけない（実際: {list(outcome.reasons)}）")
    return InitiativeResult(sc, outcome, failures)


def run_all_initiative(scenarios: Iterable[InitiativeScenario]) -> list[InitiativeResult]:
    return [run_initiative_scenario(s) for s in scenarios]


__all__ = [
    "InitiativeResult",
    "InitiativeScenario",
    "load_initiative_scenarios",
    "parse_initiative_scenario",
    "run_all_initiative",
    "run_initiative_scenario",
]

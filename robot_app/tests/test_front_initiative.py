"""InitiativePolicy（自発発話）のシナリオ評価と単体テスト（#59）。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from reachy_front.core import EventBus, ManualClock
from reachy_front.core import events as ev
from reachy_front.core.events import Event
from reachy_front.core.settings import ProactiveSettings
from reachy_front.harness.initiative_scenarios import (
    InitiativeScenario,
    load_initiative_scenarios,
    parse_initiative_scenario,
    run_initiative_scenario,
)
from reachy_front.harness.scenarios import ScenarioError
from reachy_front.social.initiative import (
    InitiativeManager,
    PersonInfo,
    ProactiveIntent,
    Trigger,
    decide,
)
from reachy_front.world import RobotState, TrackState, World, WorldState

DIR = Path(__file__).resolve().parent.parent / "scenarios" / "initiative"
SCENARIOS = load_initiative_scenarios(DIR)


def test_there_are_enough_scenarios():
    assert len(SCENARIOS) >= 20
    assert len({s.name for s in SCENARIOS}) == len(SCENARIOS)


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_scenario(sc: InitiativeScenario):
    r = run_initiative_scenario(sc)
    assert r.ok, f"{sc.source}: {r.failures}（{sc.description}）"


# ---------------------------------------------------------------- 形式の検査


def test_scenario_typos_are_errors():
    base = {
        "name": "x",
        "world": {"people": [{"track": 1}]},
        "trigger": {"kind": "enter", "track": 1},
        "expect": {"kind": "greet"},
    }
    parse_initiative_scenario(base)
    for patch, msg in (
        ({"trigger": {"kind": "arrive", "track": 1}}, "enter / gaze / leave"),
        ({"trigger": {"kind": "enter", "track": 9}}, "world.people にいない"),
        ({"trigger": {"kind": "enter", "trak": 1}}, "未知のキー"),
        ({"expect": {"kind": "shout"}}, "expect.kind"),
        ({"trigger": None}, "trigger が必要"),
        (
            {"trigger": {"kind": "enter", "person": {"id": "a", "familiarity": "vip"}}},
            "familiarity",
        ),
    ):
        with pytest.raises(ScenarioError, match=msg):
            parse_initiative_scenario({**base, **patch})


# ---------------------------------------------------------------- 設定の反映（単体）


def track(**kw) -> TrackState:
    return TrackState(track_id=1, status="present", entered_at=0.0, **kw)


def test_disabled_never_speaks():
    out = decide(
        WorldState(ts=100.0, tracks=(track(),), robot=RobotState(server_connected=True)),
        Trigger("enter", track(), PersonInfo("p", "regular")),
        settings=ProactiveSettings(PROACTIVE_ENABLED=False),  # pyright: ignore[reportCallIssue]
    )
    assert out.kind is None and out.reasons == ("disabled",)


def test_thresholds_come_from_settings():
    t = track(eye_contact=True, eye_contact_since=98.0)  # 2 秒見つめている
    w = WorldState(ts=100.0, tracks=(t,), robot=RobotState(server_connected=True))
    trig = Trigger("gaze", t, PersonInfo("p", "regular"))
    assert decide(w, trig).kind == "engage"
    slow = ProactiveSettings(PROACTIVE_ENGAGE_SEC=3.0)  # pyright: ignore[reportCallIssue]
    assert decide(w, trig, settings=slow).reasons == ("gaze_too_short",)


def test_no_timer_anywhere_in_the_module():
    import reachy_front.social.initiative as m

    src = Path(m.__file__).read_text()
    assert "call_later" not in src and "asyncio.sleep" not in src and "call_at" not in src


# ---------------------------------------------------------------- イベントとの接続


@pytest.fixture
async def clock() -> ManualClock:
    return ManualClock(0.0)


@pytest.fixture
async def bus(clock: ManualClock) -> AsyncIterator[EventBus]:
    b = EventBus(clock=clock)  # イベントの時刻はバスの時計（ManualClock）で付く
    yield b
    await b.close()


async def settle(bus: EventBus) -> None:
    await bus.drain(1)
    await asyncio.sleep(0)


def make(bus: EventBus, people: dict[str, PersonInfo] | None = None):
    world = World(WorldState(robot=RobotState(server_connected=True)))
    world.attach(bus)
    intents: list[ProactiveIntent] = []
    mgr = InitiativeManager(
        world,
        bus,
        person_info=lambda pid: (people or {}).get(pid or ""),
        on_intent=intents.append,
        settings=ProactiveSettings(PROACTIVE_ENGAGE_SEC=0.5, PROACTIVE_MIN_GAP=0),  # pyright: ignore[reportCallIssue]
    )
    mgr.attach()
    decided: list[Event] = []
    bus.subscribe(ev.ProactiveDecided, decided.append)
    return world, mgr, intents, decided


def face(bus: EventBus) -> None:
    bus.publish(ev.FaceTracked(track_id=1, cx=0.5, cy=0.5, width_frac=0.3))


async def test_enter_event_makes_a_greeting_intent(bus):
    _, _, intents, decided = make(bus, {"p1": PersonInfo("p1", "regular")})
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    await settle(bus)
    assert [(i.kind, i.strategy, i.person_id) for i in intents] == [
        ("greet", "greet:regular", "p1")
    ]
    assert [e.intent for e in decided if isinstance(e, ev.ProactiveDecided)] == ["greet"]


async def test_sustained_gaze_engages_once_without_any_timer(bus, clock):
    world, _, intents, _ = make(bus, {"p1": PersonInfo("p1", "regular")})
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    await settle(bus)
    intents.clear()
    clock.advance(10.0)
    bus.publish(ev.EyeContactChanged(track_id=1, active=True))
    for _ in range(11):  # カメラのフレームごとの顔の更新
        clock.advance(0.1)
        face(bus)
        await settle(bus)
    assert [i.kind for i in intents] == ["engage"]  # 0.5 秒を超えた最初のフレームで 1 回だけ
    assert world.snapshot().conversation.last_proactive is not None


async def test_leave_after_long_stay_sees_off(bus, clock):
    _, _, intents, _ = make(bus, {"p1": PersonInfo("p1", "regular")})
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    clock.advance(1.0)
    face(bus)
    await settle(bus)
    intents.clear()
    clock.advance(300.0)
    bus.publish(ev.PersonLeft(track_id=1, person_id="p1"))
    await settle(bus)
    assert [i.kind for i in intents] == ["see_off"]


async def test_passer_by_gets_no_see_off(bus, clock):
    _, _, intents, _ = make(bus, {"p1": PersonInfo("p1", "regular")})
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    await settle(bus)
    intents.clear()
    clock.advance(10.0)
    bus.publish(ev.PersonLeft(track_id=1, person_id="p1"))
    await settle(bus)
    assert intents == []


async def test_manager_keeps_each_persons_gap(bus, clock):
    world = World(WorldState(robot=RobotState(server_connected=True)))
    world.attach(bus)
    intents: list[ProactiveIntent] = []
    people = {"p1": PersonInfo("p1", "regular"), "p2": PersonInfo("p2", "regular")}
    InitiativeManager(
        world,
        bus,
        person_info=lambda pid: people.get(pid or ""),
        on_intent=intents.append,
    ).attach()

    async def answered() -> None:  # 依頼への応答が終わった（応答待ちの印を外す）
        bus.publish(ev.TurnEnded(turn_id="t"))
        await settle(bus)

    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    await settle(bus)
    await answered()
    clock.advance(5.0)
    bus.publish(ev.PersonEntered(track_id=2, person_id="p2"))
    await settle(bus)
    await answered()
    clock.advance(5.0)  # p1 には 10 秒前、p2 には 5 秒前（間隔は 15 秒）
    bus.publish(ev.PersonEntered(track_id=3, person_id="p1"))  # p1 がすぐ戻ってきた
    await settle(bus)
    assert [(i.kind, i.person_id) for i in intents] == [("greet", "p1"), ("greet", "p2")]
    clock.advance(10.0)  # p1 に最後に話しかけてから 20 秒
    bus.publish(ev.PersonEntered(track_id=4, person_id="p1"))
    await settle(bus)
    assert [(i.kind, i.person_id) for i in intents][-1] == ("greet", "p1")


async def test_a_second_request_waits_for_the_first_response(bus, clock):
    world = World(WorldState(robot=RobotState(server_connected=True)))
    world.attach(bus)
    intents: list[ProactiveIntent] = []
    people = {"p1": PersonInfo("p1", "regular"), "p2": PersonInfo("p2", "regular")}
    InitiativeManager(
        world, bus, person_info=lambda pid: people.get(pid or ""), on_intent=intents.append
    ).attach()
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    await settle(bus)
    clock.advance(2.0)  # 最初の依頼の応答はまだ始まっていない
    bus.publish(ev.PersonEntered(track_id=2, person_id="p2"))
    await settle(bus)
    assert [i.person_id for i in intents] == ["p1"]


def test_reducer_keeps_last_proactive_time_per_person():
    from reachy_front.world import reduce

    s = WorldState()
    for pid, ts in (("p1", 100.0), ("p2", 105.0), ("p1", 120.0), (None, 130.0)):
        s = reduce(
            s, ev.ProactiveDecided(intent="greet", person_id=pid).model_copy(update={"ts": ts})
        )
    c = s.conversation
    assert dict(c.proactive_at) == {"p1": 120.0, "p2": 105.0}
    assert c.last_proactive == 130.0 and c.last_proactive_person_id is None
    assert c.last_proactive_for("p2") == 130.0  # 名前のない相手への発話は、全員の間隔に数える
    assert WorldState().conversation.last_proactive_for("p1") is None


def test_reducer_tracks_the_pending_response_until_the_first_sentence():
    from reachy_front.world import reduce

    def at(ts: float, e: Event) -> Event:
        return e.model_copy(update={"ts": ts})

    s = reduce(WorldState(), at(10.0, ev.FloorDecided(utt_id="u1", decision="respond")))
    assert s.conversation.awaiting_response_since == 10.0 and s.conversation.active_turn_id is None
    s = reduce(s, at(11.0, ev.SentenceReceived(turn_id="t1", idx=0, text="はい")))
    assert s.conversation.awaiting_response_since is None and s.conversation.active_turn_id == "t1"
    s = reduce(WorldState(), at(20.0, ev.FloorDecided(utt_id="u2", decision="ignore")))
    assert s.conversation.awaiting_response_since is None  # 無視は応答を頼んでいない
    s = reduce(WorldState(), at(30.0, ev.ProactiveDecided(intent="greet", person_id="p1")))
    assert s.conversation.awaiting_response_since == 30.0  # 自発発話の依頼も、応答待ち
    s = reduce(s, at(31.0, ev.TurnEnded(turn_id="t9")))  # 文が来ないまま（エラーで）終わった
    assert s.conversation.awaiting_response_since is None


async def test_two_entries_in_one_loop_iteration_make_only_one_request(bus):
    world = World(WorldState(robot=RobotState(server_connected=True)))
    world.attach(bus)
    intents: list[ProactiveIntent] = []
    people = {"p1": PersonInfo("p1", "regular"), "p2": PersonInfo("p2", "regular")}
    InitiativeManager(
        world, bus, person_info=lambda pid: people.get(pid or ""), on_intent=intents.append
    ).attach()
    bus.publish(ev.PersonEntered(track_id=1, person_id="p1"))
    bus.publish(ev.PersonEntered(track_id=2, person_id="p2"))  # World が畳み込む前に届く
    await settle(bus)
    assert [i.person_id for i in intents] == ["p1"]


def test_cancelled_previous_turn_does_not_clear_the_replacements_pending_mark():
    from reachy_front.world import reduce

    def at(ts: float, e: Event) -> Event:
        return e.model_copy(update={"ts": ts})

    # 前のターン t1 の応答中に、新しい依頼（respond）が出て、t1 が取り消された
    s = reduce(WorldState(), at(1.0, ev.SentenceReceived(turn_id="t1", idx=0, text="えっと")))
    s = reduce(s, at(5.0, ev.FloorDecided(utt_id="u2", decision="respond")))
    assert s.conversation.awaiting_response_since == 5.0
    s = reduce(s, at(5.1, ev.TurnEnded(turn_id="t1", cancelled=True)))
    assert s.conversation.awaiting_response_since == 5.0  # 新しい依頼の印は残る
    s = reduce(s, at(5.5, ev.SentenceReceived(turn_id="t2", idx=0, text="はい")))
    assert s.conversation.awaiting_response_since is None


async def test_one_engagement_per_gaze_even_after_identification_and_other_greetings(bus, clock):
    world = World(WorldState(robot=RobotState(server_connected=True)))
    world.attach(bus)
    intents: list[ProactiveIntent] = []
    people = {"p1": PersonInfo("p1", "regular"), "p2": PersonInfo("p2", "regular")}
    InitiativeManager(
        world,
        bus,
        person_info=lambda pid: people.get(pid or ""),
        on_intent=intents.append,
        settings=ProactiveSettings(PROACTIVE_ENGAGE_SEC=0.5, PROACTIVE_MIN_GAP=0),  # pyright: ignore[reportCallIssue]
    ).attach()

    async def answered() -> None:
        bus.publish(ev.TurnEnded(turn_id="t"))
        await settle(bus)

    bus.publish(ev.PersonEntered(track_id=1))  # まだ誰かわからない
    await settle(bus)
    await answered()
    intents.clear()
    clock.advance(1.0)
    bus.publish(ev.EyeContactChanged(track_id=1, active=True))
    clock.advance(1.0)
    face(bus)
    await settle(bus)
    await answered()
    assert [(i.kind, i.person_id) for i in intents] == [("engage", None)]
    bus.publish(ev.PersonIdentified(track_id=1, person_id="p1", score=0.9))  # 見つめの途中で同定
    clock.advance(1.0)
    bus.publish(ev.PersonEntered(track_id=2, person_id="p2"))  # 別の人に挨拶
    await settle(bus)
    await answered()
    for _ in range(5):  # 同じ見つめが続く
        clock.advance(10.0)
        face(bus)
        await settle(bus)
    assert [(i.kind, i.person_id) for i in intents] == [("engage", None), ("greet", "p2")]
    bus.publish(ev.EyeContactChanged(track_id=1, active=False))  # 目をそらして…
    await settle(bus)
    clock.advance(1.0)
    bus.publish(ev.EyeContactChanged(track_id=1, active=True))  # また見つめた（新しい見つめ）
    clock.advance(1.0)
    face(bus)
    await settle(bus)
    assert [(i.kind, i.person_id) for i in intents][-1] == ("engage", "p1")

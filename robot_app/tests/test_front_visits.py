"""来訪ログの記録と来訪の確定（#48）。境界条件。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from reachy_front.core import EventBus, FrontSettings, ManualClock
from reachy_front.core import events as ev
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.store import MemoryStore
from reachy_front.memory.visits import VisitRecorder

GAP = 600.0


class Wall:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    s.create_person(now=0.0, person_id="alice")
    s.create_person(now=0.0, person_id="bob")
    yield s
    s.close()


def make(store: MemoryStore) -> tuple[VisitRecorder, Wall]:
    wall = Wall()
    return VisitRecorder(store, reentry_s=GAP, wall_clock=wall), wall


def enter(rec: VisitRecorder, track: int, person: str | None = "alice") -> None:
    rec.on_event(ev.PersonEntered(track_id=track, person_id=person))


def leave(rec: VisitRecorder, track: int) -> None:
    rec.on_event(ev.PersonLeft(track_id=track))


def spans(store: MemoryStore, pid: str = "alice") -> list[tuple[float, float | None]]:
    return [(v.entered_at, v.left_at) for v in store.visits(pid)]


def test_entering_and_leaving_makes_one_visit(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1)
    wall.t += 300
    leave(rec, 1)
    assert spans(store) == [(1_000_000.0, 1_000_300.0)]


def test_visit_is_open_while_the_person_is_in_the_room(store: MemoryStore) -> None:
    rec, _ = make(store)
    enter(rec, 1)
    assert spans(store) == [(1_000_000.0, None)]
    assert rec.current_visit("alice") is not None


def test_reentry_exactly_at_the_gap_continues_the_same_visit(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1)
    wall.t += 100
    leave(rec, 1)
    wall.t += GAP  # ちょうど T 秒
    enter(rec, 2)
    assert len(store.visits("alice")) == 1 and spans(store)[0][1] is None  # 退出が取り消された
    wall.t += 50
    leave(rec, 2)
    assert spans(store) == [(1_000_000.0, 1_000_000 + 100 + GAP + 50)]


def test_reentry_just_after_the_gap_is_a_new_visit(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1)
    wall.t += 100
    leave(rec, 1)
    wall.t += GAP + 1
    enter(rec, 2)
    assert len(store.visits("alice")) == 2


def test_two_tracks_of_the_same_person_are_one_visit_until_both_leave(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1)
    wall.t += 10
    enter(rec, 2)  # 追跡が切れて、別のトラックで映り直した
    assert len(store.visits("alice")) == 1
    wall.t += 10
    leave(rec, 1)
    assert spans(store)[0][1] is None  # もう 1 つのトラックがまだいる
    wall.t += 10
    leave(rec, 2)
    assert spans(store) == [(1_000_000.0, 1_000_030.0)]


def test_two_people_have_separate_visits(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1, "alice")
    enter(rec, 2, "bob")
    wall.t += 60
    leave(rec, 1)
    assert spans(store, "alice")[0][1] == 1_000_060.0 and spans(store, "bob")[0][1] is None


def test_unknown_person_is_not_recorded_until_identified(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1, None)
    assert store.visits("alice") == []
    wall.t += 5
    rec.on_event(ev.PersonIdentified(track_id=1, person_id="alice", score=0.9))
    assert spans(store) == [(1_000_005.0, None)]  # 分かった時点から
    leave(rec, 1)
    assert spans(store)[0][1] is not None


def test_identification_of_someone_not_in_the_room_is_ignored(store: MemoryStore) -> None:
    rec, _ = make(store)
    rec.on_event(
        ev.PersonIdentified(track_id=7, person_id="alice", score=0.9)
    )  # 通りすがり（入室していない）
    assert store.visits("alice") == []


def test_unidentified_identification_and_repeats_are_harmless(store: MemoryStore) -> None:
    rec, _ = make(store)
    enter(rec, 1)
    rec.on_event(
        ev.PersonIdentified(track_id=1, person_id="alice", score=0.9)
    )  # 同じ人（二重に数えない）
    rec.on_event(ev.PersonIdentified(track_id=1, person_id=None, score=0.1))
    assert len(store.visits("alice")) == 1


def test_a_track_that_turns_out_to_be_someone_else_moves_the_visit(store: MemoryStore) -> None:
    rec, wall = make(store)
    enter(rec, 1, "alice")
    wall.t += 20
    rec.on_event(ev.PersonIdentified(track_id=1, person_id="bob", score=0.95))  # 取り違えだった
    assert spans(store, "alice") == [(1_000_000.0, 1_000_020.0)]
    assert spans(store, "bob") == [(1_000_020.0, None)]


def test_leaving_without_entering_is_ignored(store: MemoryStore) -> None:
    rec, _ = make(store)
    leave(rec, 99)
    assert store.visits("alice") == []


def test_mark_greeted_sets_the_flag_only_for_people_in_the_room(store: MemoryStore) -> None:
    rec, _ = make(store)
    assert not rec.mark_greeted("alice")
    enter(rec, 1)
    assert rec.mark_greeted("alice") and store.visits("alice")[0].greeted


def test_start_closes_visits_left_open_by_a_crash(store: MemoryStore) -> None:
    store.add_visit("alice", 500.0)
    rec, _ = make(store)
    assert rec.start() == 1
    assert spans(store) == [(500.0, 500.0)]


def test_person_still_in_the_room_after_a_quick_restart_continues_their_visit(
    store: MemoryStore,
) -> None:
    store.add_visit("alice", 999_990.0)  # 落ちる 10 秒前に入室
    rec, _wall = make(store)
    rec.start()
    enter(rec, 1)  # 再起動後、映り直して入室
    assert spans(store) == [(999_990.0, None)]  # 来訪は増えない


def test_person_back_long_after_a_crash_is_a_new_visit(store: MemoryStore) -> None:
    store.add_visit("alice", 900_000.0)  # 1 日以上前の、閉じられなかった来訪
    rec, _wall = make(store)
    rec.start()
    enter(rec, 1)
    assert len(store.visits("alice")) == 2


async def test_events_over_the_bus_drive_the_recorder(store: MemoryStore) -> None:
    clock = ManualClock()
    bus = EventBus(clock)
    rec, wall = make(store)
    rec.attach(bus)
    bus.publish(ev.PersonEntered(track_id=1, person_id="alice"))
    await bus.drain()
    wall.t += 30
    bus.publish(ev.PersonLeft(track_id=1))
    await bus.drain()
    await bus.close()
    assert spans(store) == [(1_000_000.0, 1_000_030.0)]


def test_reentry_setting_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REACHY_VISIT_REENTRY_S", raising=False)
    assert FrontSettings().memory.visit_reentry_s == 600

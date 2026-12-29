"""context の組み立て（#50）。"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from reachy_front.memory.context import build_context
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.store import MemoryStore

TZ = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 25, 10, 0, tzinfo=TZ).timestamp()
DAY = 86400.0


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    s.create_person(now=0.0, person_id="alice")
    s.create_person(now=0.0, person_id="bob")
    s.set_name("alice", "アリス")
    yield s
    s.close()


def ctx(store, pid, **kw):
    return build_context(store, pid, now=NOW, people_count=1, tz=TZ, **kw)


def test_unidentified_has_no_person(store):
    c = ctx(store, None)
    assert c.person is None and c.situation.people_count == 1
    assert ctx(store, "ghost").person is None


def test_first_time_profile(store):
    store.add_visit("alice", NOW - 5)
    p = ctx(store, "alice").person
    assert p and p.name == "アリス" and p.familiarity == "first_time"
    assert (p.visit_count, p.streak_days, p.days_absent) == (1, 1, None)


def test_current_visit_excluded_from_history(store):
    store.add_visit("alice", NOW - 3 * DAY)
    store.end_visit(1, NOW - 3 * DAY + 60)
    store.add_visit("alice", NOW - 5)
    p = ctx(store, "alice").person
    assert p and p.familiarity == "new" and p.days_absent == 3 and p.visit_count == 2


def test_returning_today(store):
    v = store.add_visit("alice", NOW - 3600)
    store.end_visit(v, NOW - 3000)
    store.add_visit("alice", NOW - 5)
    p = ctx(store, "alice").person
    assert p and p.familiarity == "returning_today"


def test_facts_newest_first_and_capped(store):
    for i in range(8):
        store.add_fact("alice", f"事実{i}", now=100.0 + i)
    p = ctx(store, "alice", max_facts=3).person
    assert p and p.facts == ["事実7", "事実6", "事実5"]


def test_last_summary_latest_by_date(store):
    store.add_episode("alice", "2026-12-01", "古い")
    store.add_episode("alice", "2026-12-20", "新しい")
    p = ctx(store, "alice").person
    assert p and p.last_summary == "新しい"
    assert ctx(store, "bob").person.last_summary is None  # type: ignore[union-attr]


def test_refused_stores_no_summary(store):
    store.set_consent("alice", "refused")
    store.add_episode("alice", "2026-12-20", "x")
    assert store.last_summary("alice") is None


def test_situation(store):
    c = build_context(store, None, now=NOW, people_count=3, others_present=["ボブ", ""], tz=TZ)
    assert c.situation.local_time.utcoffset() == timedelta(hours=9)
    assert c.situation.local_time.hour == 10
    assert c.situation.others_present == ["ボブ"]


def test_first_visitor_today(store):
    store.add_visit("bob", NOW - 600)
    store.add_visit("alice", NOW - 5)
    assert ctx(store, "alice").situation.first_visitor_today is False
    assert ctx(store, "bob").situation.first_visitor_today is True


def test_first_visitor_ignores_yesterday(store):
    store.add_visit("bob", NOW - DAY)
    store.add_visit("alice", NOW - 5)
    assert ctx(store, "alice").situation.first_visitor_today is True


def test_forgotten_person_has_no_profile(store):
    store.add_visit("alice", NOW - 5)
    store.forget_person("alice")
    assert ctx(store, "alice").person is None


def test_long_text_is_clamped(store):
    store.set_name("alice", "あ" * 50)
    store.add_fact("alice", "い" * 300, now=1.0)
    p = ctx(store, "alice").person
    assert p and len(p.name or "") == 32 and len(p.facts[0]) == 200


def test_unidentified_after_known_visitor_is_not_first(store):
    store.add_visit("bob", NOW - 600)
    assert ctx(store, None).situation.first_visitor_today is False
    assert ctx(store, "ghost").situation.first_visitor_today is False


def test_unidentified_with_no_visits_today_is_first(store):
    assert ctx(store, None).situation.first_visitor_today is True


def test_long_others_names_are_clamped(store):
    c = ctx(store, None, others_present=["い" * 50])
    assert c.situation.others_present == ["い" * 32]

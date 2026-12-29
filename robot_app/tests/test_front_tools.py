"""ロボット側ツール lab_presence / recall_person（#52）。"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import SecretStr

from reachy_front.client import LinkConfig, ServerClient
from reachy_front.core import EventBus
from reachy_front.memory import tools
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.store import MemoryStore
from reachy_front.memory.tools import RobotTools, normalize_name
from reachy_protocol.messages import FloorDecision, UtteranceEnd, UtteranceFeatures
from reachy_protocol.testing.fake_robot import default_context
from reachy_protocol.testing.fake_server import FakeServer, FakeServerConfig
from reachy_protocol.transport import memory_pair

TZ = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 25, 15, 0, tzinfo=TZ).timestamp()
DAY = 86400.0


def at(h: int, m: int = 0, days_ago: int = 0) -> float:
    return (datetime(2026, 12, 25, h, m, tzinfo=TZ) - timedelta(days=days_ago)).timestamp()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    for pid, name in (("alice", "アリス"), ("bob", "Bob"), ("carol", None)):
        s.create_person(now=0.0, person_id=pid, name=name)
    yield s
    s.close()


@pytest.fixture
def t(store: MemoryStore) -> RobotTools:
    return RobotTools(store, wall_clock=lambda: NOW, tz=TZ)


# ---------------------------------------------------------------- lab_presence


def test_presence_lists_named_visitors_today(store, t):
    v = store.add_visit("alice", at(9, 5))
    store.end_visit(v, at(10))
    store.add_visit("bob", at(13, 30))
    r = t.lab_presence()
    assert r == {
        "today": [
            {"name": "アリス", "arrived": "09:05", "here_now": False},
            {"name": "Bob", "arrived": "13:30", "here_now": True},
        ],
        "unnamed_count": 0,
    }


def test_presence_counts_each_person_once_with_first_arrival(store, t):
    v = store.add_visit("alice", at(9))
    store.end_visit(v, at(10))
    store.add_visit("alice", at(14))
    r = t.lab_presence()
    assert r["today"] == [{"name": "アリス", "arrived": "09:00", "here_now": True}]  # type: ignore[index]


def test_presence_ignores_yesterday(store, t):
    store.add_visit("alice", at(23, 0, days_ago=1))
    assert t.lab_presence() == {"today": [], "unnamed_count": 0}


def test_presence_hides_names_of_unnamed_and_counts_them(store, t):
    store.add_visit("carol", at(11))
    assert t.lab_presence() == {"today": [], "unnamed_count": 1}


def test_presence_excludes_refused_people_entirely(store, t):
    store.add_visit("alice", at(9))
    store.add_visit("carol", at(9, 30))
    store.set_consent("alice", "refused")
    store.set_consent("carol", "refused")
    assert t.lab_presence() == {"today": [], "unnamed_count": 0}


# ---------------------------------------------------------------- recall_person


def test_recall_found(store, t):
    store.add_visit("alice", at(9, days_ago=3))
    v = store.add_visit("alice", at(9, days_ago=1))
    store.end_visit(v, at(10, days_ago=1))
    assert t.recall_person("アリス") == {
        "found": True,
        "name": "アリス",
        "visit_count": 2,
        "last_visit_date": "2026-12-24",
        "days_ago": 1,
        "here_now": False,
    }


def test_recall_does_not_reveal_facts_or_summaries(store, t):
    store.add_fact("alice", "青が好き", now=1.0)
    store.add_episode("alice", "2026-12-20", "卒論の相談")
    store.add_visit("alice", at(9))
    assert "青が好き" not in str(t.recall_person("アリス"))
    assert "卒論" not in str(t.recall_person("アリス"))


@pytest.mark.parametrize(
    "q", ["アリスさん", " アリス ", "ｱﾘｽ", "BOB", "bob君", "Bobちゃん", "Bob-san", "bob san"]
)
def test_recall_matches_loosely(store, t, q):
    assert t.recall_person(q)["found"] is True  # type: ignore[index]


def test_recall_unknown_and_unvisited(store, t):
    assert t.recall_person("ザック") == {"found": False}
    r = t.recall_person("Bob")
    assert r == {"found": True, "name": "Bob", "visit_count": 0}


def test_recall_refused_looks_like_unknown(store, t):
    store.set_consent("alice", "refused")
    assert t.recall_person("アリス") == {"found": False}


def test_recall_ambiguous_does_not_pick_one(store, t):
    store.create_person(now=0.0, person_id="alice2", name="アリスさん")
    assert t.recall_person("アリス") == {"found": False, "ambiguous": True}


def test_forgotten_person_is_gone(store, t):
    store.add_visit("alice", at(9))
    store.forget_person("alice")
    assert t.recall_person("アリス") == {"found": False}
    assert t.lab_presence() == {"today": [], "unnamed_count": 0}


def test_normalize_name_keeps_a_bare_honorific():
    assert normalize_name("さん") == "さん"


# ---------------------------------------------------------------- 呼び出しの入口


def test_call_dispatch_and_errors(t):
    assert t.call("lab_presence", {}) == {"today": [], "unnamed_count": 0}
    assert t.call("recall_person", {"name": "x"}) == {"found": False}
    for bad in ({}, {"name": ""}, {"name": 5}, {"name": "あ" * 33}):
        with pytest.raises(ValueError, match="bad_args"):
            t.call("recall_person", bad)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="unknown_tool"):
        t.call("rm_rf", {})


# ---------------------------------------------------------------- 契約（FakeServer 経由）

TOKEN = "test-token-0123456789"


@pytest.fixture
async def bus() -> AsyncIterator[EventBus]:
    b = EventBus()
    yield b
    await b.close()


async def test_contract_tool_results_over_the_link(bus, store, t):
    store.add_visit("alice", at(9))
    server = FakeServer(
        FakeServerConfig(
            token=TOKEN,
            tool_calls=[
                ("lab_presence", {}),
                ("recall_person", {"name": "アリス"}),
                ("recall_person", {}),
                ("nope", {}),
            ],
        )
    )
    served: list[asyncio.Task[None]] = []

    async def connect():
        robot_side, server_side = memory_pair()
        served.append(asyncio.create_task(server.serve(server_side)))
        return robot_side

    cfg = LinkConfig(robot_id="r", token=SecretStr(TOKEN), handshake_timeout_s=0.5)
    client = ServerClient(connect, bus, cfg, rng=random.Random(0))
    tools.attach(t, client)
    client.start()
    await asyncio.wait_for(client.ready.wait(), 2)
    assert await client.begin_utterance("u1", doa_rad=0.0)
    feats = UtteranceFeatures(duration_s=1.0, eye_contact_ratio=1.0, people_count=1)
    assert await client.end_utterance(UtteranceEnd(utt_id="u1", features=feats))
    await client.decide_floor(
        FloorDecision(utt_id="u1", decision="respond", context=default_context())
    )

    async def poll() -> None:
        while len(server.log.tool_results) < 4:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 2)
    res = sorted(server.log.tool_results, key=lambda r: r.call_id)
    assert [r.ok for r in res] == [True, True, False, False]
    assert res[0].result["today"][0]["name"] == "アリス"  # type: ignore[index]
    assert res[1].result["found"] is True  # type: ignore[index]
    assert [r.error for r in res[2:]] == ["bad_args", "unknown_tool"]
    await client.close()


def test_latin_names_ending_like_honorifics_are_kept(store, t):
    store.create_person(now=0.0, person_id="susan", name="Susan")
    store.create_person(now=0.0, person_id="su", name="Su")
    assert normalize_name("Susan") == "susan" and normalize_name("Hasan") == "hasan"
    assert t.recall_person("Susan")["name"] == "Susan"  # type: ignore[index]
    assert t.recall_person("Susanさん")["name"] == "Susan"  # type: ignore[index]
    assert t.recall_person("Su")["name"] == "Su"  # type: ignore[index]
    assert t.recall_person("Susan-san")["name"] == "Susan"  # type: ignore[index]

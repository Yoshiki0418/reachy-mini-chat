"""忘却のあと始末（person.forget の送信待ち）と未命名人物の自動削除（#54）。"""

from __future__ import annotations

import asyncio
import random
import stat
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr

from reachy_front.client import LinkConfig, ServerClient
from reachy_front.core import EventBus
from reachy_front.core import events as ev
from reachy_front.core.settings import MemorySettings
from reachy_front.memory import ops
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.ops import MemoryOpHandler
from reachy_front.memory.privacy import ForgetOutbox, PrivacyManager
from reachy_front.memory.store import MemoryStore
from reachy_protocol.messages import (
    FloorDecision,
    MemoryOp,
    PersonForget,
    UtteranceEnd,
    UtteranceFeatures,
)
from reachy_protocol.testing.fake_robot import default_context
from reachy_protocol.testing.fake_server import FakeServer, FakeServerConfig
from reachy_protocol.transport import memory_pair

DAY = 86400.0
NOW = 1_800_000_000.0


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    s.create_person(now=NOW - 100 * DAY, person_id="named", name="アリス")
    s.create_person(now=NOW - 100 * DAY, person_id="old_anon")
    s.create_person(now=NOW - 5 * DAY, person_id="new_anon")
    yield s
    s.close()


class Sender:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.sent: list[str] = []

    async def __call__(self, pid: str) -> bool:
        if self.ok:
            self.sent.append(pid)
        return self.ok


def make(store, tmp_path, sender, **kw):
    outbox = ForgetOutbox(tmp_path / "pending_forget.json")
    return PrivacyManager(store, outbox, sender, wall_clock=lambda: NOW, **kw), outbox


# ---------------------------------------------------------------- outbox


def test_outbox_persists_across_restart_and_is_private(tmp_path):
    p = tmp_path / "sub" / "o.json"
    o = ForgetOutbox(p)
    o.add(["a", "b", "a"])
    assert ForgetOutbox(p).pending() == ["a", "b"]
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    o.done("a")
    o.done("zzz")
    assert ForgetOutbox(p).pending() == ["b"]


@pytest.mark.parametrize("junk", ["not json", '{"a": 1}', '[1, "x", null]'])
def test_outbox_survives_a_broken_file(tmp_path, junk):
    p = tmp_path / "o.json"
    p.write_text(junk)
    assert ForgetOutbox(p).pending() == (["x"] if junk.startswith("[1") else [])


# ---------------------------------------------------------------- 送信


async def test_flush_sends_and_clears(store, tmp_path):
    s = Sender()
    pm, outbox = make(store, tmp_path, s)
    outbox.add(["a", "b"])
    assert await pm.flush() == 2
    assert s.sent == ["a", "b"] and outbox.pending() == []


async def test_flush_keeps_unsent_while_disconnected_then_retries(store, tmp_path):
    s = Sender(ok=False)
    pm, outbox = make(store, tmp_path, s)
    outbox.add(["a", "b"])
    assert await pm.flush() == 0
    assert outbox.pending() == ["a", "b"]
    s.ok = True
    assert await pm.flush() == 2 and outbox.pending() == []


async def test_flush_survives_a_failing_sender(store, tmp_path):
    async def boom(_: str) -> bool:
        raise RuntimeError("x")

    pm, outbox = make(store, tmp_path, boom)
    outbox.add(["a"])
    assert await pm.flush() == 0 and outbox.pending() == ["a"]


async def test_reconnect_event_triggers_flush(store, tmp_path):
    s = Sender()
    pm, outbox = make(store, tmp_path, s)
    outbox.add(["a"])
    bus = EventBus()
    pm.attach(bus)
    bus.publish(ev.ServerConnectionChanged(connected=False))
    await bus.drain(1)
    await asyncio.sleep(0.01)
    assert s.sent == []
    bus.publish(ev.ServerConnectionChanged(connected=True))
    await bus.drain(1)
    await asyncio.sleep(0.01)
    assert s.sent == ["a"]
    await pm.close()
    await bus.close()


# ---------------------------------------------------------------- 忘却


async def test_memory_op_forget_erases_and_notifies_server(store, tmp_path):
    s = Sender()
    pm, outbox = make(store, tmp_path, s)
    h = MemoryOpHandler(store, on_forgotten=pm.on_forgotten)

    ack = h.apply(MemoryOp(op_id="o1", person_id="named", op="forget"))
    assert ack.result == "applied" and not store.has_person("named")
    assert outbox.pending() == ["named"]
    await asyncio.sleep(0.01)
    assert s.sent == ["named"] and outbox.pending() == []
    await pm.close()


async def test_forget_while_offline_is_sent_later(store, tmp_path):
    s = Sender(ok=False)
    pm, _ = make(store, tmp_path, s)
    pm.on_forgotten("named")
    await asyncio.sleep(0.01)
    assert ForgetOutbox(tmp_path / "pending_forget.json").pending() == ["named"]
    await pm.close()


async def test_forget_everyone(store, tmp_path):
    s = Sender()
    pm, _ = make(store, tmp_path, s)
    ids = pm.forget_everyone()
    assert sorted(ids) == ["named", "new_anon", "old_anon"]
    assert store.person_ids() == []
    await asyncio.sleep(0.01)
    assert sorted(s.sent) == sorted(ids)
    await pm.close()


# ---------------------------------------------------------------- 自動削除


async def test_purge_unnamed_only_old_anonymous(store, tmp_path):
    s = Sender()
    pm, _ = make(store, tmp_path, s, unnamed_retention_days=30)
    assert pm.purge_unnamed() == ["old_anon"]
    assert sorted(store.person_ids()) == ["named", "new_anon"]
    await asyncio.sleep(0.01)
    assert s.sent == ["old_anon"]
    await pm.close()


async def test_purge_uses_last_visit_not_registration(store, tmp_path):
    store.add_visit("old_anon", NOW - 2 * DAY)
    pm, _ = make(store, tmp_path, Sender(), unnamed_retention_days=30)
    assert pm.purge_unnamed() == []
    await pm.close()


async def test_purge_boundary(store, tmp_path):
    store.create_person(now=NOW - 30 * DAY, person_id="edge")  # ちょうど 30 日
    store.create_person(now=NOW - 30 * DAY - 1, person_id="edge2")
    pm, _ = make(store, tmp_path, Sender(), unnamed_retention_days=30)
    assert sorted(pm.purge_unnamed()) == ["edge2", "old_anon"]
    await pm.close()


async def test_start_purges_and_loop_repeats(store, tmp_path):
    s = Sender()
    pm, _ = make(store, tmp_path, s, purge_interval_s=0.02)
    pm.start()
    await asyncio.sleep(0.01)
    assert "old_anon" in s.sent
    store.create_person(now=NOW - 90 * DAY, person_id="late_old")
    await asyncio.sleep(0.1)
    assert "late_old" in s.sent
    await pm.close()


def test_retention_default_is_30_days():
    assert MemorySettings().unnamed_retention_days == 30  # pyright: ignore[reportCallIssue]


# ---------------------------------------------------------------- 契約（FakeServer 経由）

TOKEN = "test-token-0123456789"


@pytest.fixture
async def bus() -> AsyncIterator[EventBus]:
    b = EventBus()
    yield b
    await b.close()


async def test_contract_person_forget_reaches_server_after_reconnect(bus, store, tmp_path):
    server = FakeServer(FakeServerConfig(token=TOKEN, memory_ops=[("forget", None)]))
    served: list[asyncio.Task[None]] = []

    async def connect():
        robot_side, server_side = memory_pair()
        served.append(asyncio.create_task(server.serve(server_side)))
        return robot_side

    def forgotten() -> list[str]:
        return [m.person_id for m in server.log.received if isinstance(m, PersonForget)]

    cfg = LinkConfig(robot_id="r", token=SecretStr(TOKEN), handshake_timeout_s=0.5)
    client = ServerClient(connect, bus, cfg, rng=random.Random(0))
    store.create_person(now=NOW, person_id="p-test", name="テスト")
    pm, outbox = make(store, tmp_path, client.forget_person)
    ops.attach(MemoryOpHandler(store, on_forgotten=pm.on_forgotten), client)
    pm.attach(bus)
    client.start()
    await asyncio.wait_for(client.ready.wait(), 2)
    assert await client.begin_utterance("u1", doa_rad=0.0)
    feats = UtteranceFeatures(duration_s=1.0, eye_contact_ratio=1.0, people_count=1)
    assert await client.end_utterance(UtteranceEnd(utt_id="u1", features=feats))
    await client.decide_floor(
        FloorDecision(utt_id="u1", decision="respond", context=default_context())
    )

    async def poll() -> None:
        while not (server.log.acks and forgotten()):
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 2)
    assert server.log.acks[0].result == "applied"
    assert forgotten() == ["p-test"]
    assert not store.has_person("p-test")
    await asyncio.sleep(0.02)
    assert outbox.pending() == []
    await pm.close()
    await client.close()


def test_outbox_rolls_back_when_saving_fails(tmp_path, monkeypatch):
    o = ForgetOutbox(tmp_path / "o.json")
    o.add(["a"])

    def boom() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(o, "_save", boom)
    with pytest.raises(OSError):
        o.add(["b"])
    assert o.pending() == ["a"]  # 保存されていない b を持ち続けない
    monkeypatch.undo()
    o.add(["b"])  # 再試行で、今度は保存される
    assert ForgetOutbox(tmp_path / "o.json").pending() == ["a", "b"]


def test_forget_is_not_applied_when_the_promise_cannot_be_saved(store, tmp_path, monkeypatch):
    pm, outbox = make(store, tmp_path, Sender())

    def boom() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(outbox, "_save", boom)
    h = MemoryOpHandler(store, on_forgotten=pm.on_forgotten)
    ack = h.apply(MemoryOp(op_id="o1", person_id="named", op="forget"))
    assert (ack.result, ack.reason) == ("rejected", "storage_error")
    assert store.has_person("named")  # 消していない
    assert outbox.pending() == []

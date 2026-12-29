"""memory.op の検証と適用（#51）。"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta, timezone
from pathlib import Path

import pytest
from pydantic import SecretStr

from reachy_front.client import LinkConfig, ServerClient
from reachy_front.core import EventBus
from reachy_front.memory import ops
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.ops import MemoryOpHandler, validate_episode, validate_fact, validate_name
from reachy_front.memory.store import MemoryStore
from reachy_protocol.messages import FloorDecision, MemoryOp, UtteranceEnd, UtteranceFeatures
from reachy_protocol.testing.fake_robot import default_context
from reachy_protocol.testing.fake_server import FakeServer, FakeServerConfig
from reachy_protocol.transport import memory_pair

TZ = timezone(timedelta(hours=9))
NOW = 1_800_000_000.0


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    s.create_person(now=0.0, person_id="alice")
    yield s
    s.close()


def op(kind: str, value: str | None = None, pid: str = "alice", oid: str = "o1") -> MemoryOp:
    return MemoryOp.model_validate({"op_id": oid, "person_id": pid, "op": kind, "value": value})


def handler(store: MemoryStore, **kw) -> MemoryOpHandler:
    return MemoryOpHandler(store, wall_clock=lambda: NOW, tz=TZ, **kw)


# ---------------------------------------------------------------- 検証ルール


@pytest.mark.parametrize("v", ["さくら", "Alice", "山田 太郎", "ｱﾘｽ", "  ボブ  "])
def test_valid_names(v):
    name, reason = validate_name(v)
    assert name and reason is None


@pytest.mark.parametrize(
    ("v", "why"),
    [
        ("  ", "empty"),
        ("あ" * 33, "too_long"),
        ("不明", "not_a_name"),
        ("Unknown", "not_a_name"),
        ("12345", "not_a_name"),
        ("私の名前はさくらです。", "not_a_name"),
        ("a@b.com", "not_a_name"),
        ("さくら\nボブ", "bad_chars"),
        ("my name is not known here", "not_a_name"),
    ],
)
def test_invalid_names(v, why):
    assert validate_name(v) == (None, why)


def test_name_is_nfkc_normalized():
    assert validate_name("ＡＬＩＣＥ")[0] == "ALICE"


@pytest.mark.parametrize("v", ["好きな色は青", "コーヒーが好き", "研究テーマは音声認識"])
def test_valid_facts(v):
    assert validate_fact(v)[0] == v


@pytest.mark.parametrize(
    "v",
    [
        "パスワードは abc",
        "電話は 090-1234-5678",
        "メールは a@example.com",
        "https://example.com を見ている",
        "うつ病で通院している",
        "支持政党は〇〇",
        "クレジットカード番号 4111 1111 1111 1111",
    ],
)
def test_sensitive_facts_blocked(v):
    assert validate_fact(v) == (None, "sensitive")


def test_fact_limits():
    assert validate_fact("い" * 201) == (None, "too_long")
    assert validate_fact(" ") == (None, "empty")
    assert validate_fact("a\x00b") == (None, "bad_chars")


def test_episode_only_blocks_secret_like_strings():
    assert validate_episode("病気の話をした。年収の話題は避けた。")[0]  # 語では弾かない
    assert validate_episode("連絡先は a@b.co") == (None, "sensitive")
    assert validate_episode("あ" * 1001) == (None, "too_long")


# ---------------------------------------------------------------- 適用


def test_set_name_applied_and_overwritten(store):
    h = handler(store)
    assert h.apply(op("set_name", "さくら")).result == "applied"
    assert store.name("alice") == "さくら"
    h.apply(op("set_name", "ハナ", oid="o2"))
    assert store.name("alice") == "ハナ"


def test_ack_carries_op_id(store):
    a = handler(store).apply(op("set_name", "さくら", oid="xyz"))
    assert (a.op_id, a.result, a.reason) == ("xyz", "applied", None)


def test_rejected_set_name_keeps_old_name(store):
    h = handler(store)
    h.apply(op("set_name", "さくら"))
    a = h.apply(op("set_name", "不明", oid="o2"))
    assert (a.result, a.reason) == ("rejected", "not_a_name")
    assert store.name("alice") == "さくら"


def test_add_fact_applied_with_source_and_duplicate_rejected(store):
    h = handler(store)
    assert h.apply(op("add_fact", "好きな色は青")).result == "applied"
    a = h.apply(op("add_fact", "好きな色は青", oid="o2"))
    assert (a.result, a.reason) == ("rejected", "duplicate")
    assert store.facts("alice") == ["好きな色は青"]
    row = store._conn.execute("SELECT source FROM facts").fetchone()  # pyright: ignore[reportPrivateUsage]
    assert row["source"] == "o1"


def test_sensitive_fact_not_stored(store):
    a = handler(store).apply(op("add_fact", "パスワードは hunter2"))
    assert (a.result, a.reason) == ("rejected", "sensitive")
    assert store.facts("alice") == []


def test_add_episode_stored_with_local_date(store):
    assert handler(store).apply(op("add_episode", "卒論の相談をした")).result == "applied"
    assert store.last_summary("alice") == "卒論の相談をした"
    row = store._conn.execute("SELECT date FROM episodes").fetchone()  # pyright: ignore[reportPrivateUsage]
    assert row["date"] == "2027-01-15"  # NOW(UTC 2027-01-15 08:00) の JST の日付


def test_unknown_person_rejected(store):
    a = handler(store).apply(op("add_fact", "x", pid="ghost"))
    assert (a.result, a.reason) == ("rejected", "unknown_person")
    assert handler(store).apply(op("forget", pid="ghost")).reason == "unknown_person"


def test_consent_refused_blocks_writes(store):
    store.set_consent("alice", "refused")
    h = handler(store)
    for o in (op("set_name", "さくら"), op("add_fact", "青が好き"), op("add_episode", "話した")):
        assert h.apply(o).reason == "consent_refused"
    assert store.name("alice") is None and store.facts("alice") == []


def test_forget_erases_and_notifies(store):
    store.set_name("alice", "さくら")
    store.add_fact("alice", "青が好き", now=1.0)
    seen: list[str] = []
    a = handler(store, on_forgotten=seen.append).apply(op("forget"))
    assert a.result == "applied" and seen == ["alice"]
    assert not store.has_person("alice")


def test_forget_allowed_even_when_consent_refused(store):
    store.set_consent("alice", "refused")
    assert handler(store).apply(op("forget")).result == "applied"


# ---------------------------------------------------------------- 契約（FakeServer 経由）

TOKEN = "test-token-0123456789"


@pytest.fixture
async def bus() -> AsyncIterator[EventBus]:
    b = EventBus()
    yield b
    await b.close()


async def test_contract_ops_applied_and_acked_over_the_link(bus, store):
    store.create_person(now=0.0, person_id="p-test")
    server = FakeServer(
        FakeServerConfig(
            token=TOKEN,
            memory_ops=[
                ("set_name", "さくら"),
                ("add_fact", "青が好き"),
                ("add_fact", "不明の番号 090-1111-2222"),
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
    ops.attach(handler(store), client)
    client.start()
    await asyncio.wait_for(client.ready.wait(), 2)
    assert await client.begin_utterance("u1", doa_rad=0.0)
    assert await client.end_utterance(
        UtteranceEnd(
            utt_id="u1",
            features=UtteranceFeatures(duration_s=1.0, eye_contact_ratio=1.0, people_count=1),
        )
    )
    await client.decide_floor(
        FloorDecision(utt_id="u1", decision="respond", context=default_context())
    )

    async def poll() -> None:
        while len(server.log.acks) < 3:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 2)
    got = {a.op_id: (a.result, a.reason) for a in server.log.acks}
    assert got == {
        "o1": ("applied", None),
        "o2": ("applied", None),
        "o3": ("rejected", "sensitive"),
    }
    assert store.name("p-test") == "さくら" and store.facts("p-test") == ["青が好き"]
    await client.close()


@pytest.mark.parametrize(
    "v", ["連絡先は０９０－１２３４－５６７８", "メールはａｌｉｃｅ＠ｅｘａｍｐｌｅ．ｃｏｍ"]
)
def test_full_width_secrets_blocked_in_episodes_and_facts(v):
    assert validate_episode(v) == (None, "sensitive")
    assert validate_fact(v) == (None, "sensitive")


@pytest.mark.parametrize("v", ["2027-01-15に学会で発表する予定", "２０２７/１/１５に締め切り"])
def test_calendar_dates_are_not_secrets(v):
    assert validate_episode(v)[0] and validate_fact(v)[0]


def test_date_does_not_hide_a_phone_number():
    assert validate_fact("2027-01-15 に 090-1234-5678 へ")[1] == "sensitive"


@pytest.mark.parametrize(
    "v", ["連絡先は0120-12-3456", "連絡先は0570-00-0000", "番号 2027-13-45-6789"]
)
def test_phone_numbers_that_look_like_dates_are_blocked(v):
    assert validate_fact(v) == (None, "sensitive")
    assert validate_episode(v) == (None, "sensitive")


def test_email_with_date_like_local_part_is_blocked():
    v = "連絡先は 2027-01-15@example.com"
    assert validate_fact(v) == (None, "sensitive")
    assert validate_episode(v) == (None, "sensitive")


@pytest.mark.parametrize("v", ["連絡先は090(1234)5678", "連絡先は（０３）１２３４－５６７８"])
def test_phone_numbers_with_parentheses_are_blocked(v):
    assert validate_fact(v) == (None, "sensitive")
    assert validate_episode(v) == (None, "sensitive")

"""事実メモリの整理（重複・矛盾・上限・鮮度。#53）。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from reachy_front.core.settings import MemorySettings
from reachy_front.memory.context import build_context
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.facts import Plan, normalize_fact, plan_add
from reachy_front.memory.ops import MemoryOpHandler
from reachy_front.memory.store import MemoryStore
from reachy_protocol.messages import MemoryOp

# ---------------------------------------------------------------- 純粋関数


def test_normalize_ignores_width_case_punctuation_and_endings():
    assert normalize_fact("Ｃｏｆｆｅｅが 好き！") == normalize_fact("coffeeが好き")
    assert normalize_fact("好きな色は青です。") == normalize_fact("好きな色は青")
    assert normalize_fact("青が好きだよ") == normalize_fact("青が好き")


def test_same_after_normalization_is_skipped():
    assert plan_add("好きな色は青です", [(1, "好きな色は青")]) == Plan(skip=True)


def test_covered_by_a_more_detailed_existing_fact_is_skipped():
    assert plan_add("音声認識を研究している", [(1, "研究室で音声認識を研究している")]).skip


def test_more_detailed_new_fact_replaces_the_old():
    p = plan_add("研究室で音声認識を研究している", [(1, "音声認識を研究している"), (2, "猫が好き")])
    assert p == Plan(skip=False, replace_ids=[1])


def test_short_text_is_not_treated_as_contained():
    assert plan_add("青が好きな猫", [(1, "猫")]) == Plan()  # 短い語を含むだけでは同じ話題としない
    assert plan_add("猫", [(1, "猫を飼っている")]) == Plan()


def test_single_valued_change_replaces():
    assert plan_add("好きな色は赤", [(1, "好きな色は青")]) == Plan(replace_ids=[1])
    assert plan_add("出身は大阪", [(1, "出身は京都"), (2, "猫が好き")]).replace_ids == [1]


def test_multi_valued_topics_are_kept_side_by_side():
    assert plan_add("趣味はゲーム", [(1, "趣味は読書")]) == Plan()
    assert plan_add("好きな食べ物はラーメン", [(1, "好きな食べ物はカレー")]) == Plan()


def test_single_valued_other_key_does_not_conflict():
    assert plan_add("出身は大阪", [(1, "好きな色は青")]) == Plan()


# ---------------------------------------------------------------- ストア


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "memory.db", Keyring())
    s.create_person(now=0.0, person_id="alice")
    yield s
    s.close()


def test_store_skips_near_duplicates(store):
    assert store.add_fact("alice", "好きな色は青", now=1.0)
    assert not store.add_fact("alice", "好きな色は青です。", now=2.0)
    assert store.facts("alice") == ["好きな色は青"]


def test_store_replaces_on_conflict_and_extension(store):
    store.add_fact("alice", "好きな色は青", now=1.0)
    store.add_fact("alice", "好きな色は赤", now=2.0)
    assert store.facts("alice") == ["好きな色は赤"]
    store.add_fact("alice", "音声認識を研究している", now=3.0)
    store.add_fact("alice", "研究室で音声認識を研究している", now=4.0)
    assert store.facts("alice") == ["好きな色は赤", "研究室で音声認識を研究している"]


def test_cap_evicts_least_recently_used(store):
    for i in range(5):
        store.add_fact("alice", f"趣味その{i}は番号{i}の活動", now=100.0 + i)
    store.touch_facts("alice", ["趣味その0は番号0の活動"], now=1000.0)  # 0 を使った
    store.add_fact("alice", "新しい事実はとても新しい内容", now=2000.0, max_n=5)
    left = store.facts("alice")
    assert len(left) == 5
    assert "趣味その0は番号0の活動" in left  # 使ったので残る
    assert "趣味その1は番号1の活動" not in left  # 一番使われていない
    assert "新しい事実はとても新しい内容" in left


def test_cap_applies_after_replacement(store):
    store.add_fact("alice", "好きな色は青", now=1.0)
    store.add_fact("alice", "猫を飼っている", now=2.0)
    store.add_fact("alice", "好きな色は赤", now=3.0, max_n=2)  # 置き換えで 2 件のまま
    assert sorted(store.facts("alice")) == ["好きな色は赤", "猫を飼っている"]


def test_touch_is_rate_limited(store):
    store.add_fact("alice", "猫を飼っている", now=1.0)
    store.touch_facts("alice", ["猫を飼っている"], now=10_000.0)
    store.touch_facts("alice", ["猫を飼っている"], now=10_100.0)  # 1 時間以内は更新しない
    row = store._conn.execute("SELECT last_used_at FROM facts").fetchone()  # pyright: ignore[reportPrivateUsage]
    assert row["last_used_at"] == 10_000.0


def test_context_uses_and_keeps_fresh_facts(store):
    for i in range(4):
        store.add_fact("alice", f"趣味その{i}は番号{i}の活動", now=100.0 + i)
    c = build_context(store, "alice", now=5000.0, people_count=1, max_facts=2)
    assert c.person and c.person.facts == ["趣味その3は番号3の活動", "趣味その2は番号2の活動"]
    store.add_fact("alice", "新入りの事実はとても新しい", now=6000.0)
    c = build_context(store, "alice", now=7000.0, people_count=1, max_facts=2)
    assert c.person and c.person.facts[0] == "新入りの事実はとても新しい"


def test_ops_handler_respects_the_cap_and_reports_duplicates(store):
    h = MemoryOpHandler(store, wall_clock=lambda: 1.0, max_facts=2)

    def op(oid: str, v: str) -> MemoryOp:
        return MemoryOp.model_validate(
            {"op_id": oid, "person_id": "alice", "op": "add_fact", "value": v}
        )

    assert h.apply(op("1", "猫を飼っている")).result == "applied"
    assert h.apply(op("2", "猫を飼っています。")).reason == "duplicate"
    h.apply(op("3", "コーヒーが好きで毎日飲む"))
    h.apply(op("4", "週末は登山をしている"))
    assert len(store.facts("alice")) == 2


def test_default_cap_is_30():
    assert MemorySettings().max_facts == 30  # pyright: ignore[reportCallIssue]


def test_single_valued_correction_wins_over_containment():
    assert plan_add("好きな色は青", [(1, "好きな色は青緑")]) == Plan(replace_ids=[1])
    assert plan_add("好きな色は青緑", [(1, "好きな色は青")]) == Plan(replace_ids=[1])
    assert plan_add("好きな色は青です", [(1, "好きな色は青")]) == Plan(skip=True)


def test_numeric_separators_are_kept():
    assert normalize_fact("毎朝1.5km走る") != normalize_fact("毎朝15km走る")
    assert plan_add("毎朝15km走る", [(1, "毎朝1.5km走る")]) == Plan()
    assert normalize_fact("1,000円") != normalize_fact("1000円")
    assert normalize_fact("犬が好き.") == normalize_fact("犬が好き")  # 文の句点は無視


def test_negation_change_is_a_correction_not_a_duplicate():
    assert plan_add("猫を飼っています", [(1, "猫を飼っていません")]) == Plan(replace_ids=[1])
    assert plan_add("猫を飼っていません", [(1, "猫を飼っています")]) == Plan(replace_ids=[1])
    assert plan_add("猫を飼っています。", [(1, "猫を飼っている")]) == Plan(
        skip=True
    )  # 否定の違いがなければ従来どおり


def test_sentence_endings_do_not_eat_the_value():
    assert normalize_fact("妹の名前はあやです") != normalize_fact("妹の名前はあやねです")
    assert plan_add("好きな色はあかね", [(1, "好きな色はあか")]) == Plan(replace_ids=[1])
    assert normalize_fact("猫が好きですよ") == normalize_fact("猫が好き")

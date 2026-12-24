"""人物メモリの SQLite 化・マイグレーション・people.json の移行（#47）。"""

from __future__ import annotations

import json
import sqlite3
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from reachy_front.core import FrontSettings
from reachy_front.memory import db
from reachy_front.memory.crypto import Keyring
from reachy_front.memory.migrate_people import migrate_people_json
from reachy_front.memory.store import MemoryStore, pack_vector, unpack_vector

NAME = "山田太郎"
FACT = "コーヒーが好き"
VEC = [0.25, -0.5, 0.125, 1.0]


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore.open(tmp_path / "m" / "memory.db", Keyring())
    yield s
    s.close()


# ---------------------------------------------------------------- スキーマとマイグレーション


def test_fresh_db_gets_the_schema_with_secure_permissions(tmp_path: Path) -> None:
    path = tmp_path / "m" / "memory.db"
    conn = db.connect(path)
    assert db.migrate(conn) == [1]
    assert db.schema_version(conn) == db.latest_version()
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"persons", "face_embeddings", "visits", "facts", "episodes"} <= tables
    assert conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    conn.close()


def test_face_rows_have_no_person_id_column(store: MemoryStore) -> None:
    cols = [r[1] for r in store._conn.execute("PRAGMA table_info(face_embeddings)")]  # pyright: ignore[reportPrivateUsage]
    assert "person_id" not in cols and "link_tag" in cols


def test_migrating_twice_is_a_noop(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "memory.db")
    db.migrate(conn)
    assert db.migrate(conn) == []
    conn.close()


def test_later_migrations_apply_in_order_and_keep_data(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "memory.db")
    db.migrate(conn)
    conn.execute("INSERT INTO persons (id, created_at) VALUES ('p1', 1.0)")
    more = (*db.MIGRATIONS, db.Migration(2, "ALTER TABLE persons ADD COLUMN note TEXT;"))
    assert db.migrate(conn, more) == [2]
    assert conn.execute("SELECT id, note FROM persons").fetchone()["id"] == "p1"
    assert db.schema_version(conn) == 2
    conn.close()


def test_failed_migration_rolls_back_and_keeps_the_old_version(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "memory.db")
    db.migrate(conn)
    bad = (
        *db.MIGRATIONS,
        db.Migration(2, "ALTER TABLE persons ADD COLUMN a TEXT; SELECT * FROM nope;"),
    )
    with pytest.raises(sqlite3.OperationalError):
        db.migrate(conn, bad)
    assert db.schema_version(conn) == 1
    assert "a" not in [r[1] for r in conn.execute("PRAGMA table_info(persons)")]
    conn.close()


def test_db_newer_than_the_app_is_refused(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "memory.db")
    conn.execute("PRAGMA user_version = 99")
    with pytest.raises(db.SchemaError):
        db.migrate(conn)
    conn.close()


def test_non_consecutive_migration_versions_are_rejected(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "memory.db")
    with pytest.raises(db.SchemaError):
        db.migrate(conn, (db.Migration(1, "SELECT 1;"), db.Migration(3, "SELECT 1;")))
    conn.close()


# ---------------------------------------------------------------- ストア


def test_person_round_trip(store: MemoryStore) -> None:
    pid = store.create_person(now=10.0, name=NAME)
    assert pid.startswith("p_") and store.has_person(pid)
    assert store.name(pid) == NAME
    store.set_name(pid, "  佐藤  ")
    assert store.name(pid) == "佐藤"
    assert store.consent(pid) == "unknown"
    store.set_consent(pid, "refused")
    assert store.consent(pid) == "refused"


def test_embeddings_are_capped_and_found_by_link_tag(store: MemoryStore) -> None:
    pid = store.create_person(now=1.0)
    other = store.create_person(now=1.0)
    for i in range(10):
        added = store.add_embedding(pid, [float(i)] * 4, now=2.0, max_n=8)
        assert added == (i < 8)
    store.add_embedding(other, VEC, now=2.0)
    assert len(store.embeddings(pid)) == 8 and store.embeddings(other) == [tuple(VEC)]


def test_facts_dedupe_and_blank_are_ignored(store: MemoryStore) -> None:
    pid = store.create_person(now=1.0)
    assert store.add_fact(pid, FACT, now=2.0, source="op1")
    assert not store.add_fact(pid, f" {FACT} ", now=3.0)
    assert not store.add_fact(pid, "   ", now=3.0)
    assert store.facts(pid) == [FACT]


def test_visits_are_ordered(store: MemoryStore) -> None:
    pid = store.create_person(now=1.0)
    store.add_visit(pid, 30.0, greeted=True)
    store.add_visit(pid, 10.0)
    assert [(v.entered_at, v.greeted) for v in store.visits(pid)] == [(10.0, False), (30.0, True)]


def test_vector_pack_round_trip() -> None:
    assert unpack_vector(pack_vector(VEC)) == tuple(VEC)


def test_database_file_has_no_plaintext_name_fact_or_embedding(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    s = MemoryStore.open(path, Keyring())
    pid = s.create_person(now=1.0, name=NAME)
    s.add_fact(pid, FACT, now=1.0)
    s.add_embedding(pid, VEC, now=1.0)
    s.close()
    raw = path.read_bytes()
    assert NAME.encode() not in raw and FACT.encode() not in raw and pack_vector(VEC) not in raw


def test_person_without_a_data_key_reads_as_unknown_and_does_not_crash(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    ring = Keyring()
    s = MemoryStore.open(path, ring)
    pid = s.create_person(now=1.0, name=NAME)
    s.add_fact(pid, FACT, now=1.0)
    s.add_embedding(pid, VEC, now=1.0)
    s.close()
    s2 = MemoryStore.open(path, Keyring())  # 別の keyring（鍵を失った）
    assert s2.has_person(pid)
    assert s2.name(pid) is None and s2.facts(pid) == [] and s2.embeddings(pid) == []
    s2.close()


def test_swapping_ciphertext_between_rows_does_not_open(store: MemoryStore) -> None:
    pid = store.create_person(now=1.0)
    store.add_fact(pid, "一つ目", now=1.0)
    store.add_fact(pid, "二つ目", now=1.0)
    c = store._conn  # pyright: ignore[reportPrivateUsage]
    a, b = (r["enc_text"] for r in c.execute("SELECT enc_text FROM facts ORDER BY id"))
    c.execute("UPDATE facts SET enc_text = ? WHERE id = 1", (b,))
    c.execute("UPDATE facts SET enc_text = ? WHERE id = 2", (a,))
    assert store.facts(pid) == []  # 行 ID が AAD に入っているので、入れ替えると開けない


def test_new_data_key_is_persisted_before_the_row_is_written(tmp_path: Path) -> None:
    saved: list[bool] = []
    s = MemoryStore.open(
        tmp_path / "memory.db", Keyring(), lambda ring: saved.append(ring.has("p1"))
    )
    s.create_person(now=1.0, person_id="p1", name=NAME)
    assert saved == [True]
    s.add_fact("p1", FACT, now=1.0)
    assert saved == [True]  # 鍵は 1 回だけ保存（毎回ではない）
    s.close()


def test_transaction_rolls_back_everything_on_failure(store: MemoryStore) -> None:
    with pytest.raises(RuntimeError), store.transaction():
        store.create_person(now=1.0, person_id="p1", name=NAME)
        store.add_fact("p1", FACT, now=1.0)
        raise RuntimeError
    assert not store.has_person("p1")


# ---------------------------------------------------------------- people.json の移行


def write_people(path: Path, people: list[object]) -> Path:
    path.write_text(json.dumps({"people": people}, ensure_ascii=False), encoding="utf-8")
    return path


LEGACY = {
    "id": "abc123def456",
    "name": NAME,
    "facts": [FACT, "猫を飼っている", FACT],
    "embeddings": [VEC, [0.5, 0.5, 0.5, 0.5]],
    "created": 1_700_000_000.0,
    "last_seen": 1_700_100_000.0,
}


def test_legacy_people_are_imported(store: MemoryStore, tmp_path: Path) -> None:
    src = write_people(
        tmp_path / "people.json",
        [
            LEGACY,
            {
                "id": "u1",
                "name": None,
                "facts": [],
                "embeddings": [VEC],
                "created": 5.0,
                "last_seen": 0.0,
            },
        ],
    )
    rep = migrate_people_json(src, store)
    assert (rep.persons, rep.embeddings, rep.facts, rep.visits) == (2, 3, 2, 1)
    assert store.name("abc123def456") == NAME
    assert store.facts("abc123def456") == [FACT, "猫を飼っている"]
    assert store.embeddings("abc123def456") == [tuple(VEC), (0.5, 0.5, 0.5, 0.5)]
    assert [v.entered_at for v in store.visits("abc123def456")] == [1_700_100_000.0]
    assert store.name("u1") is None and store.visits("u1") == []  # 名前なし・last_seen なし


def test_migration_is_idempotent(store: MemoryStore, tmp_path: Path) -> None:
    src = write_people(tmp_path / "people.json", [LEGACY])
    migrate_people_json(src, store)
    rep = migrate_people_json(src, store)
    assert rep.persons == 0 and rep.skipped_existing == 1
    assert len(store.facts("abc123def456")) == 2 and len(store.visits("abc123def456")) == 1


def test_broken_entries_are_skipped_and_counted(store: MemoryStore, tmp_path: Path) -> None:
    src = write_people(
        tmp_path / "people.json",
        [
            "not a dict",
            {"name": "ID なし"},
            {"id": "ok1", "name": "x", "embeddings": [[1.0, "bad"], [], [float("inf")], VEC]},
        ],
    )
    # inf は JSON に書けない（Python の json は Infinity を出す）ので、そのまま読めることも確認
    rep = migrate_people_json(src, store)
    assert rep.persons == 1 and rep.embeddings == 1 and rep.skipped_invalid == 2 + 3
    assert store.embeddings("ok1") == [tuple(VEC)]


def test_embeddings_over_the_cap_are_not_imported(store: MemoryStore, tmp_path: Path) -> None:
    many = {"id": "m1", "embeddings": [[float(i)] for i in range(12)], "created": 1.0}
    rep = migrate_people_json(
        write_people(tmp_path / "people.json", [many]), store, max_embeddings=8
    )
    assert rep.embeddings == 8


def test_wrong_file_shape_is_an_error(store: MemoryStore, tmp_path: Path) -> None:
    p = tmp_path / "people.json"
    p.write_text('{"nobody": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        migrate_people_json(p, store)


def test_report_and_errors_do_not_contain_personal_data(store: MemoryStore, tmp_path: Path) -> None:
    rep = migrate_people_json(write_people(tmp_path / "people.json", [LEGACY]), store)
    text = rep.summary()
    assert NAME not in text and FACT not in text and "abc123def456" not in text


def test_failed_person_leaves_nothing_half_imported(
    store: MemoryStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = write_people(tmp_path / "people.json", [LEGACY])

    def boom(*a: object, **k: object) -> bool:
        raise OSError("disk")

    monkeypatch.setattr(store, "add_embedding", boom)
    with pytest.raises(OSError):
        migrate_people_json(src, store)
    assert not store.has_person("abc123def456")  # 取り込み済みと誤認されない
    monkeypatch.undo()
    assert migrate_people_json(src, store).persons == 1


def test_memory_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("REACHY_MEMORY_DIR", "PERSON_MAX_EMB"):
        monkeypatch.delenv(k, raising=False)
    s = FrontSettings().memory
    assert s.dir == "data/robot/memory" and s.max_embeddings == 8


def test_failed_keyring_save_does_not_leave_an_unsaved_key(tmp_path: Path) -> None:
    calls: list[bool] = []

    def flaky(ring: Keyring) -> None:
        calls.append(ring.has("p1"))
        if len(calls) == 1:
            raise OSError("disk")

    s = MemoryStore.open(tmp_path / "memory.db", Keyring(), flaky)
    with pytest.raises(OSError):
        s.create_person(now=1.0, person_id="p1", name=NAME)
    assert not s.has_person("p1")
    s.create_person(now=1.0, person_id="p1", name=NAME)  # 再試行では、もう一度保存を試みる
    assert len(calls) == 2 and s.name("p1") == NAME
    s.close()


def test_malformed_collection_fields_are_counted_and_do_not_abort(
    store: MemoryStore, tmp_path: Path
) -> None:
    src = write_people(
        tmp_path / "people.json",
        [
            {"id": "a", "name": "x", "facts": 5, "embeddings": "abc", "created": 1.0},
            {"id": "b", "facts": "こんにちは", "embeddings": None, "created": 1.0},
            LEGACY,
        ],
    )
    rep = migrate_people_json(src, store)
    assert rep.persons == 3 and rep.skipped_invalid == 3
    assert store.facts("b") == []  # 文字列を 1 文字ずつの事実にしない
    assert store.name("abc123def456") == NAME  # 後ろの正常な人も取り込まれる


def test_embedding_values_that_do_not_fit_float32_are_skipped_not_fatal(
    store: MemoryStore, tmp_path: Path
) -> None:
    src = write_people(
        tmp_path / "people.json",
        [{"id": "big", "embeddings": [[1e100], VEC], "created": 1.0}, LEGACY],
    )
    rep = migrate_people_json(src, store)
    assert rep.persons == 2 and rep.embeddings == 1 + 2 and rep.skipped_invalid == 1
    assert store.embeddings("big") == [tuple(VEC)]


class _FailCommitOnce:
    """COMMIT を 1 回だけ失敗させる接続（他の接続が読んでいて busy になった状況の代わり）。"""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._c = conn
        self.failed = False

    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        if sql == "COMMIT" and not self.failed:
            self.failed = True
            raise sqlite3.OperationalError("database is locked")
        return self._c.execute(sql, *args)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> object:
        return getattr(self._c, name)


def test_failed_commit_is_rolled_back_and_the_store_stays_usable(store: MemoryStore) -> None:
    store._conn = _FailCommitOnce(store._conn)  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(sqlite3.OperationalError):
        store.create_person(now=1.0, person_id="p1")
    assert not store.has_person("p1")
    store.create_person(now=1.0, person_id="p2")  # 以降の書き込みが「トランザクション内」で落ちない
    assert store.has_person("p2")

"""人物メモリの SQLite（設計書 §3.6、#47）: 接続・スキーマ・マイグレーション。

- ファイルは 0600、ディレクトリは 0700。``PRAGMA secure_delete=ON``（消した行の中身を 0 で潰す）
- マイグレーションは ``MIGRATIONS`` に版番号つきで足していく。``PRAGMA user_version`` が現在の版。
  1 つずつトランザクションで適用し、途中で失敗したらその版は適用されない。アプリより新しい版の DB は開かない
- ``enc_*`` の列は、:mod:`.crypto` の暗号文だけが入る（平文の名前・事実・埋め込みは DB に入れない）
"""

from __future__ import annotations

import itertools
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path


class SchemaError(Exception):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    sql: str


_V1 = """
CREATE TABLE persons (
    id            TEXT PRIMARY KEY,
    enc_name      BLOB,
    created_at    REAL NOT NULL,
    consent_state TEXT NOT NULL DEFAULT 'unknown'
        CHECK (consent_state IN ('unknown', 'granted', 'refused'))
);
-- 顔の行には person_id を書かない。link_tag = HMAC(k_link, person_id)
CREATE TABLE face_embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    link_tag   BLOB NOT NULL,
    enc_vec    BLOB NOT NULL,
    quality    REAL,
    created_at REAL NOT NULL
);
CREATE INDEX face_embeddings_link_tag ON face_embeddings (link_tag);
-- 来訪ログは仮名（person_id）と時刻だけ。親密度の計算に使うので平文
CREATE TABLE visits (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  TEXT NOT NULL REFERENCES persons (id) ON DELETE CASCADE,
    entered_at REAL NOT NULL,
    left_at    REAL,
    greeted    INTEGER NOT NULL DEFAULT 0 CHECK (greeted IN (0, 1))
);
CREATE INDEX visits_person_time ON visits (person_id, entered_at);
CREATE TABLE facts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id    TEXT NOT NULL REFERENCES persons (id) ON DELETE CASCADE,
    enc_text     BLOB NOT NULL,
    created_at   REAL NOT NULL,
    last_used_at REAL,
    source       TEXT
);
CREATE INDEX facts_person ON facts (person_id);
CREATE TABLE episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   TEXT NOT NULL REFERENCES persons (id) ON DELETE CASCADE,
    date        TEXT NOT NULL,
    enc_summary BLOB NOT NULL
);
CREATE INDEX episodes_person ON episodes (person_id);
"""

MIGRATIONS: tuple[Migration, ...] = (Migration(1, _V1),)


def latest_version(migrations: tuple[Migration, ...] = MIGRATIONS) -> int:
    return migrations[-1].version if migrations else 0


def connect(path: str | Path) -> sqlite3.Connection:
    """DB を開く（なければ 0600 で作る）。スキーマは :func:`migrate` で整える。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not p.exists():
        os.close(os.open(p, os.O_CREAT | os.O_WRONLY, 0o600))  # 最初から 0600
    elif not p.is_symlink():
        os.chmod(p, 0o600)
    conn = sqlite3.connect(p, isolation_level=None)  # 明示的に BEGIN/COMMIT する
    conn.execute("PRAGMA secure_delete = ON")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def schema_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def migrate(conn: sqlite3.Connection, migrations: tuple[Migration, ...] = MIGRATIONS) -> list[int]:
    """未適用のマイグレーションを順に適用する。適用した版の一覧を返す。"""
    versions = [m.version for m in migrations]
    if (
        versions != sorted(set(versions))
        or (versions and versions[0] != 1)
        or any(b - a != 1 for a, b in itertools.pairwise(versions))
    ):
        raise SchemaError("マイグレーションの版が 1 から連続していない")
    current = schema_version(conn)
    if current > latest_version(migrations):
        raise SchemaError(
            f"DB の版（{current}）がアプリの版（{latest_version(migrations)}）より新しい。"
            "アプリを更新してから開く"
        )
    applied: list[int] = []
    for m in migrations:
        if m.version <= current:
            continue
        conn.execute("BEGIN IMMEDIATE")
        try:
            for stmt in _split(m.sql):
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {int(m.version)}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        applied.append(m.version)
    return applied


def _split(script: str) -> list[str]:
    """``executescript`` は暗黙にコミットするので、トランザクション内では 1 文ずつ流す。"""
    out: list[str] = []
    for chunk in script.split(";"):
        lines = [ln for ln in chunk.splitlines() if not ln.strip().startswith("--")]
        stmt = "\n".join(lines).strip()
        if stmt:
            out.append(stmt)
    return out


__all__ = [
    "MIGRATIONS",
    "Migration",
    "SchemaError",
    "connect",
    "latest_version",
    "migrate",
    "schema_version",
]

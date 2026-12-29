"""人物メモリのストア（#47）。名前・事実・埋め込みは、人ごとのデータ鍵で暗号化して DB に入れる（設計書 §3.7）。

- 暗号文の AAD は「テーブル名・行 ID・person_id」。別の行や別の人へ付け替えると開けない
- データ鍵がない人（忘却した・keyring を失った）の分は、**開けない = 見えない**ものとして扱い、
  例外にしない（呼び出し側は「知らない来訪者」として扱う）
- 顔の埋め込みの行は ``link_tag`` で引く。person_id は書かない
- 平文の名前・事実・埋め込みは、ログにも例外メッセージにも出さない
"""

from __future__ import annotations

import secrets
import sqlite3
import struct
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import db
from .crypto import CryptoError, Keyring, make_aad, seal, unseal
from .facts import plan_add

ConsentState = Literal["unknown", "granted", "refused"]


@dataclass(frozen=True)
class Visit:
    id: int
    person_id: str
    entered_at: float
    left_at: float | None
    greeted: bool


def new_person_id() -> str:
    return "p_" + secrets.token_hex(6)


def pack_vector(vec: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(raw: bytes) -> tuple[float, ...]:
    if len(raw) % 4:
        raise CryptoError("埋め込みの長さが不正")
    return struct.unpack(f"<{len(raw) // 4}f", raw)


class MemoryStore:
    def __init__(
        self,
        conn: sqlite3.Connection,
        keyring: Keyring,
        persist_keyring: Callable[[Keyring], None] | None = None,
    ) -> None:
        self._conn = conn
        self._ring = keyring
        self._persist = persist_keyring
        self._depth = 0
        """新しい人のデータ鍵を作ったとき、DB に暗号文を書く**前**に keyring を保存する（落ちても読める）。"""

    @classmethod
    def open(
        cls,
        path: str | Path,
        keyring: Keyring,
        persist_keyring: Callable[[Keyring], None] | None = None,
    ) -> MemoryStore:
        conn = db.connect(path)
        try:
            db.migrate(conn)
        except BaseException:
            conn.close()
            raise
        return cls(conn, keyring, persist_keyring)

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """まとめて 1 つのトランザクションにする（入れ子にできる。外側が失敗すれば全部戻る）。"""
        if self._depth > 0:
            self._depth += 1
            try:
                yield self._conn
            finally:
                self._depth -= 1
            return
        self._conn.execute("BEGIN IMMEDIATE")
        self._depth = 1
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            # COMMIT が失敗（他の接続が読んでいて busy など）しても、開いたままにしない
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        finally:
            self._depth = 0

    _tx = transaction

    # ------------------------------------------------------------ 暗号

    def _ensure_dek(self, person_id: str) -> None:
        if not self._ring.has(person_id):
            self._ring.dek(person_id, create=True)
            if self._persist is not None:
                try:
                    self._persist(self._ring)
                except BaseException:
                    self._ring.forget(
                        person_id
                    )  # 保存できなかった鍵を残さない（次は作り直して保存する）
                    raise

    def _seal(self, person_id: str, table: str, row_id: int | str, data: bytes) -> bytes:
        key = self._ring.dek(person_id)
        assert key is not None, "_ensure_dek を先に呼ぶ"
        return seal(key, data, make_aad(table, row_id, person_id))

    def _open(
        self, person_id: str, table: str, row_id: int | str, blob: bytes | None
    ) -> bytes | None:
        """開けなければ None（鍵がない・付け替えられた・壊れている）。"""
        key = self._ring.dek(person_id)
        if blob is None or key is None:
            return None
        try:
            return unseal(key, blob, make_aad(table, row_id, person_id))
        except CryptoError:
            return None

    # ------------------------------------------------------------ 人物

    def create_person(
        self, *, now: float, person_id: str | None = None, name: str | None = None
    ) -> str:
        pid = person_id or new_person_id()
        if name:
            self._ensure_dek(pid)
        with self._tx() as c:
            c.execute("INSERT INTO persons (id, created_at) VALUES (?, ?)", (pid, now))
            if name:
                c.execute(
                    "UPDATE persons SET enc_name = ? WHERE id = ?",
                    (self._seal(pid, "persons", pid, name.encode()), pid),
                )
        return pid

    def has_person(self, person_id: str) -> bool:
        return (
            self._conn.execute("SELECT 1 FROM persons WHERE id = ?", (person_id,)).fetchone()
            is not None
        )

    def person_ids(self) -> list[str]:
        return [
            r["id"] for r in self._conn.execute("SELECT id FROM persons ORDER BY created_at, id")
        ]

    def set_name(self, person_id: str, name: str) -> None:
        name = name.strip()
        if name:
            self._ensure_dek(person_id)
        with self._tx() as c:
            c.execute(
                "UPDATE persons SET enc_name = ? WHERE id = ?",
                (
                    self._seal(person_id, "persons", person_id, name.encode()) if name else None,
                    person_id,
                ),
            )

    def name(self, person_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT enc_name FROM persons WHERE id = ?", (person_id,)
        ).fetchone()
        raw = self._open(person_id, "persons", person_id, row["enc_name"]) if row else None
        return raw.decode() if raw is not None else None

    def consent(self, person_id: str) -> ConsentState | None:
        row = self._conn.execute(
            "SELECT consent_state FROM persons WHERE id = ?", (person_id,)
        ).fetchone()
        return row["consent_state"] if row else None

    def set_consent(self, person_id: str, state: ConsentState) -> None:
        with self._tx() as c:
            c.execute("UPDATE persons SET consent_state = ? WHERE id = ?", (state, person_id))

    # ------------------------------------------------------------ 顔の埋め込み

    def add_embedding(
        self,
        person_id: str,
        vec: Sequence[float],
        *,
        now: float,
        quality: float | None = None,
        max_n: int = 8,
    ) -> bool:
        """埋め込みを足す。上限 ``max_n`` 本に達していたら足さない（False）。"""
        if self.consent(person_id) == "refused":
            return False  # 「覚えないで」と言われた人の顔は保存しない
        tag = self._ring.link_tag(person_id)
        self._ensure_dek(person_id)
        with self._tx() as c:
            n = c.execute(
                "SELECT COUNT(*) FROM face_embeddings WHERE link_tag = ?", (tag,)
            ).fetchone()[0]
            if n >= max_n:
                return False
            cur = c.execute(
                "INSERT INTO face_embeddings (link_tag, enc_vec, quality, created_at) VALUES (?, x'', ?, ?)",
                (tag, quality, now),
            )
            rid = int(cur.lastrowid or 0)
            c.execute(
                "UPDATE face_embeddings SET enc_vec = ? WHERE id = ?",
                (self._seal(person_id, "face_embeddings", rid, pack_vector(vec)), rid),
            )
        return True

    def embeddings(self, person_id: str) -> list[tuple[float, ...]]:
        out: list[tuple[float, ...]] = []
        rows = self._conn.execute(
            "SELECT id, enc_vec FROM face_embeddings WHERE link_tag = ? ORDER BY id",
            (self._ring.link_tag(person_id),),
        )
        for r in rows:
            raw = self._open(person_id, "face_embeddings", r["id"], r["enc_vec"])
            if raw is not None:
                out.append(unpack_vector(raw))
        return out

    # ------------------------------------------------------------ 事実

    def add_fact(
        self,
        person_id: str,
        text: str,
        *,
        now: float,
        source: str | None = None,
        max_n: int = 30,
    ) -> bool:
        """事実を足す。同じ内容が既にあれば足さない（False）。

        詳しくなった文・値が変わった文は古い行を置き換える（:func:`plan_add`）。1 人あたり ``max_n`` 件を
        超えたら、最後に使った（なければ作った）のが古いものから捨てる。
        """
        text = text.strip()
        if not text or self.consent(person_id) == "refused":
            return False
        existing = self._facts_with_ids(person_id)
        plan = plan_add(text, existing)
        if plan.skip:
            return False
        self._ensure_dek(person_id)
        with self._tx() as c:
            for fid in plan.replace_ids:
                c.execute("DELETE FROM facts WHERE id = ?", (fid,))
            cur = c.execute(
                "INSERT INTO facts (person_id, enc_text, created_at, source) VALUES (?, x'', ?, ?)",
                (person_id, now, source),
            )
            rid = int(cur.lastrowid or 0)
            c.execute(
                "UPDATE facts SET enc_text = ? WHERE id = ?",
                (self._seal(person_id, "facts", rid, text.encode()), rid),
            )
            excess = len(existing) - len(plan.replace_ids) + 1 - max_n
            if excess > 0:
                c.execute(
                    "DELETE FROM facts WHERE id IN (SELECT id FROM facts WHERE person_id = ? AND id != ? "
                    "ORDER BY COALESCE(last_used_at, created_at), id LIMIT ?)",
                    (person_id, rid, excess),
                )
        return True

    def _facts_with_ids(self, person_id: str) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for r in self._conn.execute(
            "SELECT id, enc_text FROM facts WHERE person_id = ? ORDER BY id", (person_id,)
        ):
            raw = self._open(person_id, "facts", r["id"], r["enc_text"])
            if raw is not None:
                out.append((r["id"], raw.decode()))
        return out

    def touch_facts(
        self, person_id: str, texts: Sequence[str], *, now: float, min_gap_s: float = 3600
    ) -> None:
        """会話に使った事実の ``last_used_at`` を更新する（毎ターンの書き込みを避け、``min_gap_s`` 以内は更新しない）。"""
        wanted = set(texts)
        if not wanted:
            return
        with self._tx() as c:
            for fid, text in self._facts_with_ids(person_id):
                if text in wanted:
                    c.execute(
                        "UPDATE facts SET last_used_at = ? WHERE id = ? "
                        "AND (last_used_at IS NULL OR last_used_at < ?)",
                        (now, fid, now - min_gap_s),
                    )

    def facts(self, person_id: str) -> list[str]:
        out: list[str] = []
        for r in self._conn.execute(
            "SELECT id, enc_text FROM facts WHERE person_id = ? ORDER BY id", (person_id,)
        ):
            raw = self._open(person_id, "facts", r["id"], r["enc_text"])
            if raw is not None:
                out.append(raw.decode())
        return out

    def gallery(self) -> dict[str, list[tuple[float, ...]]]:
        """顔の同定に使う、person_id → 埋め込みの一覧（起動時に 1 回、メモリ上だけに置く）。

        データ鍵がない人・開けない埋め込みは含まれない（その人は「知らない来訪者」になる）。
        """
        out: dict[str, list[tuple[float, ...]]] = {}
        for pid in self.person_ids():
            vecs = self.embeddings(pid)
            if vecs:
                out[pid] = vecs
        return out

    # ------------------------------------------------------------ 忘却・自動削除

    def forget_person(self, person_id: str) -> bool:
        """その人のデータをすべて忘れる（暗号消去）。何かを消したら True。

        先に keyring からデータ鍵を除いて保存する（途中で落ちても、読める状態に戻らない）。そのあと
        行を消す（``secure_delete``）。もう一度呼べば、残りを片付ける。
        """
        had_key = self._ring.forget(person_id)
        if self._persist is not None:
            # 鍵がもうメモリになくても必ず保存する（前回、保存に失敗していたら、ディスクにはまだ鍵がある）。
            # 保存できなければ、行を消さずに例外にする（成功したように見せない）
            self._persist(self._ring)
        tag = self._ring.link_tag(person_id)
        with self._tx() as c:
            n = c.execute("DELETE FROM face_embeddings WHERE link_tag = ?", (tag,)).rowcount
            n += c.execute(
                "DELETE FROM persons WHERE id = ?", (person_id,)
            ).rowcount  # 来訪・事実・要約も連鎖
        return had_key or n > 0

    def forget_all(self) -> None:
        """ロボットの全データを消す（``forget_me``）。鍵も全員分捨て、``k_link`` も作り直す。"""
        self._ring.clear()
        if self._persist is not None:
            self._persist(self._ring)
        with self._tx() as c:
            for table in ("face_embeddings", "episodes", "facts", "visits", "persons"):
                c.execute(f"DELETE FROM {table}")

    def unnamed_older_than(self, *, now: float, older_than_s: float) -> list[str]:
        """名前がなく、最後の来訪（来訪がなければ登録）から ``older_than_s`` 秒を過ぎた人。"""
        rows = self._conn.execute(
            """
            SELECT p.id FROM persons p
            WHERE p.enc_name IS NULL
              AND MAX(p.created_at, COALESCE((SELECT MAX(v.entered_at) FROM visits v WHERE v.person_id = p.id), 0)) < ?
            """,
            (now - older_than_s,),
        ).fetchall()
        return [r["id"] for r in rows]

    def purge_unnamed(self, *, now: float, older_than_s: float) -> list[str]:
        """名前がなく、最後の来訪から ``older_than_s`` 秒を過ぎた人を忘れる。"""
        ids = self.unnamed_older_than(now=now, older_than_s=older_than_s)
        for pid in ids:
            self.forget_person(pid)
        return ids

    # ------------------------------------------------------------ 来訪

    def add_visit(self, person_id: str, entered_at: float, *, greeted: bool = False) -> int:
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO visits (person_id, entered_at, greeted) VALUES (?, ?, ?)",
                (person_id, entered_at, int(greeted)),
            )
        return int(cur.lastrowid or 0)

    def last_visit(self, person_id: str) -> Visit | None:
        row = self._conn.execute(
            "SELECT id, person_id, entered_at, left_at, greeted FROM visits WHERE person_id = ? "
            "ORDER BY entered_at DESC, id DESC LIMIT 1",
            (person_id,),
        ).fetchone()
        return (
            Visit(
                row["id"], row["person_id"], row["entered_at"], row["left_at"], bool(row["greeted"])
            )
            if row
            else None
        )

    def end_visit(self, visit_id: int, left_at: float) -> None:
        with self._tx() as c:
            c.execute("UPDATE visits SET left_at = ? WHERE id = ?", (left_at, visit_id))

    def reopen_visit(self, visit_id: int) -> None:
        """退出を取り消す（再入室で、同じ来訪の続きにする）。"""
        with self._tx() as c:
            c.execute("UPDATE visits SET left_at = NULL WHERE id = ?", (visit_id,))

    def mark_greeted(self, visit_id: int) -> None:
        with self._tx() as c:
            c.execute("UPDATE visits SET greeted = 1 WHERE id = ?", (visit_id,))

    def close_open_visits(self) -> int:
        """退出が記録されていない来訪（落ちたときの残り）を閉じる。退出時刻は分からないので入室時刻にする。"""
        with self._tx() as c:
            return c.execute(
                "UPDATE visits SET left_at = entered_at WHERE left_at IS NULL"
            ).rowcount

    def visits(self, person_id: str) -> list[Visit]:
        rows = self._conn.execute(
            "SELECT id, person_id, entered_at, left_at, greeted FROM visits WHERE person_id = ? ORDER BY entered_at, id",
            (person_id,),
        )
        return [
            Visit(r["id"], r["person_id"], r["entered_at"], r["left_at"], bool(r["greeted"]))
            for r in rows
        ]

    def recent_facts(self, person_id: str, limit: int) -> list[str]:
        """新しい順（最後に使った時刻、なければ作成時刻）に、最大 limit 件。"""
        out: list[str] = []
        rows = self._conn.execute(
            "SELECT id, enc_text FROM facts WHERE person_id = ? "
            "ORDER BY COALESCE(last_used_at, created_at) DESC, id DESC",
            (person_id,),
        )
        for r in rows:
            if len(out) >= limit:
                break
            raw = self._open(person_id, "facts", r["id"], r["enc_text"])
            if raw is not None:
                out.append(raw.decode())
        return out

    # ------------------------------------------------------------ 会話の要約

    def add_episode(self, person_id: str, date: str, summary: str) -> None:
        summary = summary.strip()
        if not summary or self.consent(person_id) == "refused":
            return
        self._ensure_dek(person_id)
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO episodes (person_id, date, enc_summary) VALUES (?, ?, x'')",
                (person_id, date),
            )
            rid = int(cur.lastrowid or 0)
            c.execute(
                "UPDATE episodes SET enc_summary = ? WHERE id = ?",
                (self._seal(person_id, "episodes", rid, summary.encode()), rid),
            )

    def last_summary(self, person_id: str) -> str | None:
        for r in self._conn.execute(
            "SELECT id, enc_summary FROM episodes WHERE person_id = ? ORDER BY date DESC, id DESC",
            (person_id,),
        ):
            raw = self._open(person_id, "episodes", r["id"], r["enc_summary"])
            if raw is not None:
                return raw.decode()
        return None

    def visits_since(self, since: float) -> list[Visit]:
        """全員の来訪のうち、入室が since 以降のもの（入室順）。"""
        rows = self._conn.execute(
            "SELECT id, person_id, entered_at, left_at, greeted FROM visits "
            "WHERE entered_at >= ? ORDER BY entered_at, id",
            (since,),
        )
        return [
            Visit(r["id"], r["person_id"], r["entered_at"], r["left_at"], bool(r["greeted"]))
            for r in rows
        ]


__all__ = ["ConsentState", "MemoryStore", "Visit", "new_person_id", "pack_vector", "unpack_vector"]

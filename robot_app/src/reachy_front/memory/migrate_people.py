"""旧実装の ``people.json`` を、新しい人物メモリ（SQLite・暗号化）へ取り込む（#47）。

- 旧 ``Person``: ``id, name, facts, embeddings, created, last_seen``。person_id は旧 ID をそのまま使う
- 何度流しても同じ（すでに取り込んだ person_id は飛ばす）。壊れた人物は飛ばして数だけ報告する
- ``last_seen`` が記録されていた人は、その時刻に 1 回来訪したものとして来訪ログに入れる
  （親密度の計算に、来訪の履歴が要るため）
- **名前・事実・埋め込みを、表示にもログにも出さない**（件数だけ）。元の JSON は消さない
  （確認のあと、利用者が安全に消す）
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import MemoryStore


@dataclass
class MigrationReport:
    persons: int = 0
    embeddings: int = 0
    facts: int = 0
    visits: int = 0
    skipped_existing: int = 0
    skipped_invalid: int = 0

    def summary(self) -> str:
        return (
            f"人物 {self.persons} / 埋め込み {self.embeddings} / 事実 {self.facts} / 来訪 {self.visits}"
            f"（取り込み済みで飛ばした {self.skipped_existing}、壊れていて飛ばした {self.skipped_invalid}）"
        )


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        return None
    return float(v)


FLOAT32_MAX = 3.4028234663852886e38


def _float32(v: Any) -> float | None:
    """埋め込みは float32 で保存する。float32 に収まらない値は不正として扱う。"""
    x = _num(v)
    return x if x is not None and abs(x) <= FLOAT32_MAX else None


def _vector(v: Any) -> list[float] | None:
    if not isinstance(v, list) or not v:
        return None
    out = [_float32(x) for x in v]  # pyright: ignore[reportUnknownVariableType]
    return None if any(x is None for x in out) else [x for x in out if x is not None]


def _items(value: Any, report: MigrationReport) -> list[Any]:
    """配列でなければ（文字列・数など）、その項目全体を壊れているものとして数え、空にする。"""
    if value is None:
        return []
    if not isinstance(value, list):
        report.skipped_invalid += 1
        return []
    return value  # pyright: ignore[reportUnknownVariableType]


def migrate_people_json(
    path: str | Path, store: MemoryStore, *, max_embeddings: int = 8
) -> MigrationReport:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    people = data.get("people") if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]
    if not isinstance(people, list):
        raise ValueError("people.json の形式が違う（people の配列がない）")
    report = MigrationReport()
    for d in people:  # pyright: ignore[reportUnknownVariableType]
        pid = d.get("id") if isinstance(d, dict) else None  # pyright: ignore[reportUnknownMemberType]
        if not isinstance(pid, str) or not pid:
            report.skipped_invalid += 1
            continue
        if store.has_person(pid):
            report.skipped_existing += 1
            continue
        created = _num(d.get("created")) or 0.0  # pyright: ignore[reportUnknownMemberType]
        last_seen = _num(d.get("last_seen")) or 0.0  # pyright: ignore[reportUnknownMemberType]
        name = d.get("name")  # pyright: ignore[reportUnknownMemberType]
        part = MigrationReport(persons=1)
        with store.transaction():  # 1 人ぶりが途中で切れたまま「取り込み済み」にならないように
            store.create_person(
                now=created,
                person_id=pid,
                name=name if isinstance(name, str) and name.strip() else None,
            )
            facts = _items(d.get("facts"), part)  # pyright: ignore[reportUnknownMemberType]
            embeddings = _items(d.get("embeddings"), part)  # pyright: ignore[reportUnknownMemberType]
            for fact in facts:
                if isinstance(fact, str) and store.add_fact(
                    pid, fact, now=created, source="people.json"
                ):
                    part.facts += 1
            for emb in embeddings:
                vec = _vector(emb)
                if vec is None:
                    part.skipped_invalid += 1
                elif store.add_embedding(pid, vec, now=created, max_n=max_embeddings):
                    part.embeddings += 1
            if last_seen > 0:
                store.add_visit(pid, last_seen)
                part.visits += 1
        for f in ("persons", "embeddings", "facts", "visits", "skipped_invalid"):
            setattr(report, f, getattr(report, f) + getattr(part, f))
    return report


__all__ = ["MigrationReport", "migrate_people_json"]

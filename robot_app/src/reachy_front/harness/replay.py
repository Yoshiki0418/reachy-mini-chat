"""記録したイベントを判断層に再投入して、判定の差分を出す（#37）。

記録には、入力（顔・発話・サーバーからの応答など）と、判断の結果（:data:`DECISION_TYPES`）が
混ざっている。再生では**入力だけ**を、記録した時刻どおりに（手動時計を進めながら）流し、
判断層が出し直した結果を、記録された結果と比べる。判断ロジックを変えたとき、過去の実機の
出来事で結果が変わらないか（変わるならどこか）を見られる。
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from ..core.bus import EventBus
from ..core.clock import ManualClock
from ..core.events import Event, FloorDecided, ProactiveDecided

DECISION_TYPES: tuple[type[Event], ...] = (FloorDecided, ProactiveDecided)
"""判断層の出力。再生では入力から外し、出し直させて比べる。"""

Setup = Callable[[EventBus, ManualClock], None]


@dataclass(frozen=True)
class Difference:
    kind: str
    """``changed``（結果が違う）/ ``missing``（記録にあるが再生で出ない）/ ``extra``（再生で増えた）。"""
    recorded: Event | None
    replayed: Event | None

    def describe(self) -> str:
        r = _key(self.recorded) if self.recorded else "-"
        p = _key(self.replayed) if self.replayed else "-"
        return f"{self.kind}: 記録={r} / 再生={p}"


def _key(event: Event) -> str:
    """比べる単位。``ts`` と ``trace_id`` は実行ごとに違ってよいので入れない。"""
    return event.model_dump_json(exclude={"ts", "trace_id"})


def split_decisions(
    events: Iterable[Event], decision_types: tuple[type[Event], ...] = DECISION_TYPES
) -> tuple[list[Event], list[Event]]:
    """``(入力, 判断の結果)`` に分ける。順序は保つ。"""
    inputs: list[Event] = []
    decisions: list[Event] = []
    for e in events:
        (decisions if isinstance(e, decision_types) else inputs).append(e)
    return inputs, decisions


Batches = Sequence[Sequence[Event]]


def as_batches(events: Iterable[Event]) -> list[list[Event]]:
    """1 件 1 バッチ（バッチの情報がない記録用）。"""
    return [[e] for e in events]


async def replay(
    events: Sequence[Event] | Batches,
    setup: Setup,
    *,
    decision_types: tuple[type[Event], ...] = DECISION_TYPES,
) -> list[Event]:
    """入力を流し直し、判断層が出した結果を返す。

    ``events`` はイベントの列、または :func:`load_session_batches` のバッチの列。バッチの中は
    **続けて発行してから**流し切る（ライブで、溜まったイベントを購読者がまとめて処理した状況を
    再現する）。バッチの間では流し切る。``setup(bus, clock)`` で、判断層（World など）をバスに
    つなぐ。時計は最初の時刻から始め、各バッチの最後のイベントの時刻まで進めてから流す。
    """
    batches = _normalize(events)
    inputs = [e for b in batches for e in b if not isinstance(e, decision_types)]
    clock = ManualClock(inputs[0].ts or 0.0 if inputs else 0.0)
    bus = EventBus(clock)
    out: list[Event] = []
    setup(bus, clock)
    bus.subscribe(Event, _collector(out, decision_types), name="replay-out")
    try:
        for batch in batches:
            batch_inputs = [e for e in batch if not isinstance(e, decision_types)]
            if not batch_inputs:
                continue
            last_ts = batch_inputs[-1].ts
            if last_ts is not None and last_ts > clock.now():
                clock.advance(last_ts - clock.now())
            for e in batch_inputs:
                bus.publish(e)
            await bus.drain()
    finally:
        await bus.close()
    return out


def _normalize(events: Sequence[Event] | Batches) -> list[list[Event]]:
    if events and isinstance(events[0], Event):
        return as_batches(e for e in events if isinstance(e, Event))
    return [[e for e in b if isinstance(e, Event)] for b in events if not isinstance(b, Event)]


def _collector(out: list[Event], types: tuple[type[Event], ...]) -> Callable[[Event], None]:
    def on_event(event: Event) -> None:
        if isinstance(event, types):
            out.append(event)

    return on_event


def diff_decisions(recorded: Sequence[Event], replayed: Sequence[Event]) -> list[Difference]:
    """判断の結果の差分。挿入・欠落があっても、その後ろが全部ずれて見えないように並びを合わせる。"""
    a = [_key(e) for e in recorded]
    b = [_key(e) for e in replayed]
    diffs: list[Difference] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        n = max(i2 - i1, j2 - j1)
        for k in range(n):
            r = recorded[i1 + k] if i1 + k < i2 else None
            p = replayed[j1 + k] if j1 + k < j2 else None
            kind = "changed" if r and p else ("missing" if r else "extra")
            diffs.append(Difference(kind, r, p))
    return diffs


async def check_replay(
    events: Sequence[Event] | Batches,
    setup: Setup,
    *,
    decision_types: tuple[type[Event], ...] = DECISION_TYPES,
) -> list[Difference]:
    """記録を再生して、記録された判断との差分を返す（空なら同じ判定）。"""
    _, recorded = split_decisions((e for b in _normalize(events) for e in b), decision_types)
    replayed = await replay(events, setup, decision_types=decision_types)
    return diff_decisions(recorded, replayed)


__all__ = [
    "DECISION_TYPES",
    "Difference",
    "as_batches",
    "check_replay",
    "diff_decisions",
    "replay",
    "split_decisions",
]

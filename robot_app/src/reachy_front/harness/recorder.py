"""全イベントを JSONL に記録する（#37）。実機で起きたことを、あとでオフラインで再現するため。

- 1 回の起動 = 1 ファイル ``session-YYYYmmdd-HHMMSS.jsonl``。1 行 1 イベント（:func:`dump_event`）
- 記録には**発話の文字起こしが含まれる**ので、既定では**オフ**（``REACHY_RECORD=1`` で有効）。
  音声そのもの・顔の画像・顔の特徴量は、イベントに載らないので記録されない
- 保持期限: 起動時に、期限を過ぎたファイルを消す。書き込みに失敗してもロボットは止めず、記録だけやめる
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TextIO

from ..core.bus import EventBus, Subscription
from ..core.events import Event, dump_event, load_event

log = logging.getLogger(__name__)

SESSION_GLOB = "session-*.jsonl"


def prune_sessions(
    directory: Path, retention_days: float, *, now: float | None = None
) -> list[Path]:
    """``retention_days`` より古いセッションを消す。消したファイルを返す。"""
    if retention_days <= 0 or not directory.is_dir():
        return []
    limit = (time.time() if now is None else now) - retention_days * 86400
    removed: list[Path] = []
    for path in sorted(directory.glob(SESSION_GLOB)):
        try:
            if path.is_file() and path.stat().st_mtime < limit:
                path.unlink()
                removed.append(path)
        except OSError:
            log.warning("古い記録を消せない: %s", path.name, exc_info=True)
    return removed


class SessionRecorder:
    def __init__(
        self,
        directory: str | Path,
        *,
        retention_days: float = 14,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._dir = Path(directory)
        self._retention_days = retention_days
        self._wall = wall_clock
        self._file: TextIO | None = None
        self._sub: Subscription | None = None
        self._bus: EventBus | None = None
        self.path: Path | None = None
        self.count = 0

    def start(self, bus: EventBus) -> Path | None:
        """記録を始める（動いている event loop の中で）。始められなければ None。"""
        if self._file is not None:
            raise RuntimeError("すでに記録している")
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            prune_sessions(self._dir, self._retention_days, now=self._wall())
            stamp = datetime.fromtimestamp(self._wall()).strftime("%Y%m%d-%H%M%S")
            path = self._dir / f"session-{stamp}.jsonl"
            n = 1
            while path.exists():  # 同じ秒に再起動しても上書きしない
                n += 1
                path = self._dir / f"session-{stamp}-{n}.jsonl"
            self._file = path.open("a", encoding="utf-8")
        except OSError:
            log.warning("記録を始められない（記録なしで続ける）: %s", self._dir, exc_info=True)
            return None
        self.path = path
        self._bus = bus
        self._sub = bus.subscribe(Event, self._on_event, name="recorder", max_queue=10_000)
        return path

    def _on_event(self, event: Event) -> None:
        if self._file is None:
            return
        try:
            self._file.write(dump_event(event) + "\n")
            self._file.flush()
            self.count += 1
        except OSError:
            log.warning("記録の書き込みに失敗。以降の記録をやめる", exc_info=True)
            self._close_file()

    def _close_file(self) -> None:
        f, self._file = self._file, None
        if f is not None:
            with contextlib.suppress(OSError):
                f.close()

    def stop(self) -> None:
        """記録を止めてファイルを閉じる。溜まっているイベントは、先に ``bus.drain()`` で流しておく。"""
        if self._sub is not None and self._bus is not None:
            self._bus.unsubscribe(self._sub)
        self._sub = self._bus = None
        self._close_file()


def load_session(path: str | Path) -> list[Event]:
    """記録を読む。壊れた行（電源断で途切れた末尾など）は、警告を出して飛ばす。"""
    events: list[Event] = []
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                events.append(load_event(line))
            except ValueError:
                log.warning("%s:%d を読めないので飛ばす", Path(path).name, lineno)
    return events


__all__ = ["SESSION_GLOB", "SessionRecorder", "load_session", "prune_sessions"]

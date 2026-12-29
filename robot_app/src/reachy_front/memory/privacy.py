"""忘却のあと始末（設計書 §3.6 / §3.7、#54）。

ロボットが人を忘れたら、サーバーの会話履歴も消す（``person.forget``）。サーバーに繋がっていない間や
再起動をまたいでも取りこぼさないよう、送り先のない忘却は ``ForgetOutbox``（ファイル）に残し、
つながったときに送り直す。残すのは乱数の person_id だけ（個人を特定できない）。

未命名の人物は、最後の来訪から ``unnamed_retention_days`` を過ぎたら自動で忘れる。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path

from ..core import Event, EventBus
from ..core.events import ServerConnectionChanged
from .store import MemoryStore

log = logging.getLogger(__name__)

OUTBOX_NAME = "pending_forget.json"
DAY_S = 86400.0


class ForgetOutbox:
    """サーバーへ ``person.forget`` を送り終えていない person_id の一覧。"""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._ids: dict[str, None] = dict.fromkeys(self._load())  # 順序つき集合

    def _load(self) -> list[str]:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return []
        except (OSError, ValueError):
            log.warning("忘却の送信待ちの一覧を読めない。空として扱う")
            return []
        return [x for x in data if isinstance(x, str)] if isinstance(data, list) else []

    def pending(self) -> list[str]:
        return list(self._ids)

    def add(self, ids: Iterable[str]) -> None:
        before = dict(self._ids)
        self._ids.update(dict.fromkeys(ids))
        if len(self._ids) != len(before):
            self._commit(before)

    def done(self, person_id: str) -> None:
        before = dict(self._ids)
        if self._ids.pop(person_id, 0) != 0:
            self._commit(before)

    def _commit(self, before: dict[str, None]) -> None:
        """保存できなければメモリも元に戻す（保存されていない約束を、あるものとして扱わない）。"""
        try:
            self._save()
        except BaseException:
            self._ids = before
            raise

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=self._path.name + ".")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(list(self._ids), f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


SendForget = Callable[[str], Awaitable[bool]]
"""``person.forget`` を送る。送れたら True（接続がなければ False）。"""


class PrivacyManager:
    def __init__(
        self,
        store: MemoryStore,
        outbox: ForgetOutbox,
        send_forget: SendForget,
        *,
        unnamed_retention_days: float = 30,
        purge_interval_s: float = DAY_S,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._outbox = outbox
        self._send = send_forget
        self._retention_s = unnamed_retention_days * DAY_S
        self._interval = purge_interval_s
        self._wall = wall_clock
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[object]] = set()
        self._loop_task: asyncio.Task[None] | None = None

    # ---------------------------------------------------------------- 忘却

    def on_forgotten(self, person_id: str) -> None:
        """``MemoryOpHandler`` の ``on_forgotten`` に渡す。送信待ちに入れて、すぐ送ってみる。"""
        self._outbox.add([person_id])
        self._spawn(self.flush())

    def forget_everyone(self) -> list[str]:
        """ロボットの全データを消し、全員分の ``person.forget`` を送る約束をする。"""
        ids = self._store.person_ids()
        self._outbox.add(ids)  # 先に約束してから消す（途中で落ちても送り直せる）
        self._store.forget_all()
        self._spawn(self.flush())
        return ids

    def purge_unnamed(self) -> list[str]:
        now = self._wall()
        ids = self._store.unnamed_older_than(now=now, older_than_s=self._retention_s)
        if not ids:
            return []
        self._outbox.add(ids)  # 先に約束してから消す（途中で落ちても送り直せる）
        purged = self._store.purge_unnamed(now=now, older_than_s=self._retention_s)
        log.info("未命名の人物 %d 人を自動削除", len(purged))
        self._spawn(self.flush())
        return purged

    # ---------------------------------------------------------------- 送信

    async def flush(self) -> int:
        """送り終えていない忘却を送る。送れた件数を返す。"""
        sent = 0
        async with self._lock:
            for pid in self._outbox.pending():
                try:
                    ok = await self._send(pid)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("person.forget の送信に失敗")
                    ok = False
                if not ok:
                    break  # 繋がっていない。次の接続で送り直す
                self._outbox.done(pid)
                sent += 1
        return sent

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(Event, self._on_event, name="privacy")

    def _on_event(self, event: Event) -> None:
        if isinstance(event, ServerConnectionChanged) and event.connected:
            self._spawn(self.flush())

    # ---------------------------------------------------------------- 起動と停止

    def start(self) -> None:
        """起動時に 1 回、そのあと ``purge_interval_s`` ごとに未命名の人物を片付ける。"""
        self.purge_unnamed()
        self._spawn(self.flush())
        if self._loop_task is None:
            self._loop_task = asyncio.get_running_loop().create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval)
            try:
                self.purge_unnamed()
            except Exception:
                log.exception("未命名の人物の自動削除に失敗")

    async def close(self) -> None:
        task, self._loop_task = self._loop_task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def _spawn(self, coro: Awaitable[object]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if asyncio.iscoroutine(coro):
                coro.close()  # イベントループがなければ、次の接続で送る
            return
        task = loop.create_task(coro)  # pyright: ignore[reportArgumentType]
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

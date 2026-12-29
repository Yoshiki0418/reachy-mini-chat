"""サーバーの LLM が呼ぶ、ロボット側のツール（``tool.call`` → ``tool.result``。設計書 §2.4 / §3.9）。

- ``lab_presence``: 今日来ている人（名前がわかる人だけ。同意を拒否した人は含めない）。
- ``recall_person``: 名前で引いた人の来訪の様子（最後に来た日・今いるか・来訪回数）。

返すのは来訪の事実だけ。**覚えている事実や会話の要約は返さない**（別の人に話すことになるため）。
名前の照合は NFKC・大文字小文字無視・敬称を外して行い、同名が複数いるときは ``ambiguous`` と答える。
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Callable
from datetime import datetime, tzinfo

from reachy_protocol.messages import JsonValue, Message, ToolCall

from ..client import ServerClient
from .store import MemoryStore, Visit

log = logging.getLogger(__name__)

_JA_HONORIFICS = ("さん", "くん", "君", "ちゃん", "先輩", "先生")
_LATIN_HONORIFIC = re.compile(
    r"[\s\-_.]+(?:san|kun|chan)$"
)  # Susan や Hasan を削らないよう区切りを要求
NAME_MAX = 32
MAX_PEOPLE = 20


def normalize_name(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).strip().casefold()
    t = _LATIN_HONORIFIC.sub("", t)
    for h in _JA_HONORIFICS:
        if t.endswith(h) and len(t) > len(h):
            return t[: -len(h)].strip()
    return t


class RobotTools:
    def __init__(
        self,
        store: MemoryStore,
        *,
        wall_clock: Callable[[], float] = time.time,
        tz: tzinfo | None = None,
    ) -> None:
        self._store = store
        self._wall = wall_clock
        self._tz = tz

    # ---------------------------------------------------------------- 実行

    def call(self, name: str, args: dict[str, JsonValue]) -> JsonValue:
        """ツールを実行する。未知の名前・不正な引数は ``ValueError``（符号だけのメッセージ）。"""
        if name == "lab_presence":
            return self.lab_presence()
        if name == "recall_person":
            raw = args.get("name")
            if not isinstance(raw, str) or not raw.strip() or len(raw) > NAME_MAX:
                raise ValueError("bad_args")
            return self.recall_person(raw)
        raise ValueError("unknown_tool")

    # ---------------------------------------------------------------- ツール

    def _day_start(self, now: float) -> float:
        local = datetime.fromtimestamp(now, self._tz)
        return local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()

    def _hhmm(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, self._tz).strftime("%H:%M")

    def _visible(self, person_id: str) -> bool:
        return self._store.consent(person_id) != "refused"

    def lab_presence(self) -> JsonValue:
        now = self._wall()
        first: dict[str, Visit] = {}
        present: set[str] = set()
        for v in self._store.visits_since(self._day_start(now)):
            if not self._visible(v.person_id):
                continue
            first.setdefault(v.person_id, v)
            if v.left_at is None:
                present.add(v.person_id)
        people: list[JsonValue] = []
        unnamed = 0
        for pid, v in first.items():
            name = self._store.name(pid)
            if not name:
                unnamed += 1
                continue
            people.append(
                {"name": name, "arrived": self._hhmm(v.entered_at), "here_now": pid in present}
            )
        return {"today": people[:MAX_PEOPLE], "unnamed_count": unnamed}

    def recall_person(self, name: str) -> JsonValue:
        key = normalize_name(name)
        matches = [
            pid
            for pid in self._store.person_ids()
            if self._visible(pid) and (n := self._store.name(pid)) and normalize_name(n) == key
        ]
        if not matches:
            return {"found": False}
        if len(matches) > 1:
            return {"found": False, "ambiguous": True}
        pid = matches[0]
        visits = self._store.visits(pid)
        out: dict[str, JsonValue] = {
            "found": True,
            "name": self._store.name(pid),
            "visit_count": len(visits),
        }
        if visits:
            last = visits[-1]
            now = self._wall()
            today = datetime.fromtimestamp(now, self._tz).date()
            last_day = datetime.fromtimestamp(last.entered_at, self._tz).date()
            out["last_visit_date"] = last_day.isoformat()
            out["days_ago"] = (today - last_day).days
            out["here_now"] = last.left_at is None
        return out


def attach(tools: RobotTools, link: ServerClient) -> None:
    """ServerClient に登録する。tool.call を実行し、結果を tool.result で返す。"""

    async def on_call(msg: Message) -> None:
        assert isinstance(msg, ToolCall)
        try:
            result = tools.call(msg.name, msg.args)
        except ValueError as e:
            await link.reply_tool_result(msg.call_id, ok=False, error=str(e) or "bad_args")
        except Exception:
            log.exception("ツール %s に失敗", msg.name)
            await link.reply_tool_result(msg.call_id, ok=False, error="failed")
        else:
            await link.reply_tool_result(msg.call_id, ok=True, result=result)

    link.on_message(ToolCall, on_call)


__all__ = ["RobotTools", "attach", "normalize_name"]

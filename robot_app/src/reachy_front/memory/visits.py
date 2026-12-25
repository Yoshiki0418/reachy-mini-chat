"""来訪ログの記録と、来訪の確定（#48）。入室・同定・退室のイベントから ``visits`` を作る。

- **来訪** = 人物が研究室に入ってから、出るまで。``PersonEntered`` で始まり、同じ人の**すべてのトラック**が
  ``PersonLeft`` になったとき終わる（顔が隠れて追跡が切れ、別のトラックで映り直しても、1 回の来訪）
- **再入室**: 退出から ``reentry_s`` 秒以内に戻ったら、同じ来訪の続き（退出を取り消す）。それより
  あとなら、新しい来訪。トイレや電話で出てすぐ戻っても、来訪が増えない
- 誰か分からない入室（``person_id`` が ``None``）は記録しない。あとで ``PersonIdentified`` で分かった
  時点で、その人が部屋にいるなら、そこから来訪にする
- 時刻は壁時計（日をまたいで比べるため。バスの時刻は起動からの秒数）。テストでは差し替える
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ..core.bus import EventBus
from ..core.events import Event, PersonEntered, PersonIdentified, PersonLeft
from .store import MemoryStore


class VisitRecorder:
    def __init__(
        self,
        store: MemoryStore,
        *,
        reentry_s: float = 600,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._reentry_s = reentry_s
        self._wall = wall_clock
        self._present: set[int] = set()  # 入室したトラック
        self._person_of: dict[int, str] = {}  # 来訪として数えているトラック → 人
        self._tracks_of: dict[str, set[int]] = {}
        self._visit_of: dict[str, int] = {}

    def start(self) -> int:
        """起動時に、前回の落ちたときの未退出の来訪を閉じる。閉じた数を返す。"""
        return self._store.close_open_visits()

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(Event, self.on_event, name="visit-recorder")

    # ------------------------------------------------------------ イベント

    def on_event(self, event: Event) -> None:
        if isinstance(event, PersonEntered):
            self._present.add(event.track_id)
            if event.person_id:
                self._join(event.track_id, event.person_id)
        elif isinstance(event, PersonIdentified):
            if event.person_id and event.track_id in self._present:
                self._join(event.track_id, event.person_id)
        elif isinstance(event, PersonLeft):
            self._present.discard(event.track_id)
            self._leave_track(event.track_id)

    def current_visit(self, person_id: str) -> int | None:
        """いま部屋にいる人の、来訪の ID（挨拶したことの記録などに使う）。"""
        return self._visit_of.get(person_id)

    def mark_greeted(self, person_id: str) -> bool:
        vid = self._visit_of.get(person_id)
        if vid is None:
            return False
        self._store.mark_greeted(vid)
        return True

    # ------------------------------------------------------------ 内部

    def _join(self, track_id: int, person_id: str) -> None:
        current = self._person_of.get(track_id)
        if current == person_id:
            return
        if current is not None:  # 同定し直した（別の人だった）
            self._leave_track(track_id)
        self._person_of[track_id] = person_id
        tracks = self._tracks_of.setdefault(person_id, set())
        tracks.add(track_id)
        if len(tracks) > 1 or person_id in self._visit_of:
            return  # すでに来訪の途中（別のトラックで映り直した）
        now = self._wall()
        last = self._store.last_visit(person_id)
        if (
            last is not None
            and last.left_at is not None
            and 0 <= now - last.left_at <= self._reentry_s
        ):
            self._store.reopen_visit(last.id)
            self._visit_of[person_id] = last.id
        else:
            self._visit_of[person_id] = self._store.add_visit(person_id, now)

    def _leave_track(self, track_id: int) -> None:
        person_id = self._person_of.pop(track_id, None)
        if person_id is None:
            return
        tracks = self._tracks_of.get(person_id, set())
        tracks.discard(track_id)
        if tracks:
            return  # 同じ人の別のトラックがまだ映っている
        self._tracks_of.pop(person_id, None)
        vid = self._visit_of.pop(person_id, None)
        if vid is not None:
            self._store.end_visit(vid, self._wall())


__all__ = ["VisitRecorder"]

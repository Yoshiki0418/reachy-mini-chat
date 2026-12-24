"""トラックごとのアイコンタクトの継続・解除と、発話区間の視線率（#43）。

- :class:`EyeContactTracker`: 毎フレームの「生」の判定（:func:`.gaze.is_eye_contact`）から、
  トラックごとにアイコンタクトの開始・解除を決め、``EyeContactChanged`` を返す。
  生の検知が ``grace_s`` 秒なければ解除（瞬きや検出の抜けで途切れさせない）。旧実装と同じ
- :class:`UtteranceGazeMeter`: バスのイベントから、発話の間にアイコンタクトがあった割合を、
  時間で重みを付けて求める（``utterance.end`` の ``eye_contact_ratio`` 用）
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..core.bus import EventBus
from ..core.events import (
    Event,
    EyeContactChanged,
    PersonLeft,
    SpeechEnded,
    SpeechStarted,
)


@dataclass
class _State:
    last_raw: float
    since: float
    active: bool = False


class EyeContactTracker:
    def __init__(self, grace_s: float = 0.4) -> None:
        self._grace = grace_s
        self._tracks: dict[int, _State] = {}

    def update(self, raw: Mapping[int, bool], now: float) -> list[EyeContactChanged]:
        """1 フレーム分。``raw`` は、いま映っているトラックの「生」の判定（映っていないトラックは含めない）。"""
        out: list[EyeContactChanged] = []
        # 先に、生の検知が途切れて猶予を過ぎたものを解除する（猶予のあとに戻ってきたら、新しい開始）
        for track_id, st in self._tracks.items():
            if st.active and now - st.last_raw > self._grace:
                st.active = False
                out.append(EyeContactChanged(track_id=track_id, active=False))
        for track_id, looking in raw.items():
            if not looking:
                continue
            st = self._tracks.get(track_id)
            if st is None:
                st = self._tracks[track_id] = _State(last_raw=now, since=now)
            if not st.active:
                st.since = now  # 新しいアイコンタクトの開始
                st.active = True
                out.append(EyeContactChanged(track_id=track_id, active=True))
            st.last_raw = now
        self._tracks = {t: st for t, st in self._tracks.items() if st.active}
        return out

    def forget(self, track_id: int) -> list[EyeContactChanged]:
        """トラックを見失ったとき。アイコンタクト中なら、解除を返す。"""
        st = self._tracks.pop(track_id, None)
        if st is not None and st.active:
            return [EyeContactChanged(track_id=track_id, active=False)]
        return []

    def active(self, track_id: int, now: float) -> bool:
        st = self._tracks.get(track_id)
        return st is not None and st.active and now - st.last_raw <= self._grace

    def duration(self, track_id: int, now: float) -> float:
        """いまのアイコンタクトの継続秒数（していなければ 0）。"""
        st = self._tracks.get(track_id)
        if st is None or not self.active(track_id, now):
            return 0.0
        return max(0.0, now - st.since)


class UtteranceGazeMeter:
    """発話の間に、誰かとアイコンタクトがあった時間の割合。

    ``attach`` するとバスのイベントで動く。``SpeechEnded`` のときに計算して溜め、``take(utt_id)`` で
    受け取る（受け取らなかった分は、古いものから捨てる）。
    """

    def __init__(self, *, keep: int = 32) -> None:
        self._active: set[int] = set()
        self._utt_id: str | None = None
        self._started: float = 0.0
        self._mark: float = 0.0
        self._looking_s: float = 0.0
        self._ratios: dict[str, float] = {}
        self._keep = keep

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(Event, self.on_event, name="utterance-gaze")

    def on_event(self, event: Event) -> None:
        ts = event.ts or 0.0
        if isinstance(event, EyeContactChanged):
            self._advance(ts)
            (self._active.add if event.active else self._active.discard)(event.track_id)
        elif isinstance(event, PersonLeft):
            self._advance(ts)
            self._active.discard(event.track_id)
        elif isinstance(event, SpeechStarted):
            self._utt_id, self._started, self._mark, self._looking_s = event.utt_id, ts, ts, 0.0
        elif isinstance(event, SpeechEnded) and self._utt_id == event.utt_id:
            self._advance(ts)
            span = ts - self._started
            ratio = min(1.0, self._looking_s / span) if span > 0 else float(bool(self._active))
            self._ratios[event.utt_id] = ratio
            while len(self._ratios) > self._keep:
                del self._ratios[next(iter(self._ratios))]
            self._utt_id = None

    def _advance(self, ts: float) -> None:
        if self._utt_id is not None and ts > self._mark:
            if self._active:
                self._looking_s += ts - self._mark
            self._mark = ts

    def take(self, utt_id: str) -> float | None:
        """その発話の視線率（0〜1）。計算していなければ None。一度受け取ったら消える。"""
        return self._ratios.pop(utt_id, None)


__all__ = ["EyeContactTracker", "UtteranceGazeMeter"]

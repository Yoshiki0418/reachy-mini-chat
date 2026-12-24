"""顔の検出結果をトラッカーに通し、``FaceTracked`` をバスへ発行する薄い層（#41）。

検出器（YuNet）は ``FaceDetector`` の形で差し込む。カメラ・検出器のつなぎ込みは実機で確かめる。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import FaceTracked
from .tracker import Box, FaceTracker, TrackerUpdate


class FaceDetector(Protocol):
    def detect(self, frame: Any) -> Sequence[Box]:
        """フレームから顔の箱（ピクセル）を返す。"""
        ...


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, v))


class FaceTrackingStage:
    def __init__(self, tracker: FaceTracker, bus: EventBus, clock: Clock) -> None:
        self._tracker = tracker
        self._bus = bus
        self._clock = clock

    def process(self, boxes: Sequence[Box], frame_w: int, frame_h: int) -> TrackerUpdate:
        """1 フレーム分の箱（ピクセル）を通し、映っている人ごとに ``FaceTracked`` を発行する。

        返り値の ``lost``（見失った猶予が切れた ``track_id``）は、入室・退室の判定（#45）が使う。
        """
        result = self._tracker.update(list(boxes), self._clock.now())
        for f in result.faces:
            self._bus.publish(
                FaceTracked(
                    track_id=f.track_id,
                    cx=_clamp01(f.box.cx / frame_w),
                    cy=_clamp01(f.box.cy / frame_h),
                    width_frac=_clamp01(f.box.w / frame_w),
                )
            )
        return result


__all__ = ["FaceDetector", "FaceTrackingStage"]

"""多人数の顔トラッカー（#41、設計書 §3.1）。検出された顔の箱に、フレームをまたいで同じ ``track_id`` を振る。

**純粋ロジック**（カメラ・検出器・バスに依存しない）。検出器が返した箱を受け取り、時刻を引数で受け取る。

- 割り当て: 前のフレームの箱と新しい箱を、IoU（重なり）で、足りなければ中心の距離
  （顔の大きさに対する比）で結ぶ。近いペアから貪欲に決める（同時に映る顔は数人なので十分）
- ``min_hits`` フレーム続けて映るまで、人としては報告しない（一瞬の誤検出で入室扱いにしない）
- 映らなくなっても ``max_age_s`` の間は同じ ``track_id`` を取っておく（顔が横を向く・手で隠れる・
  検出が 1〜2 フレーム抜ける）。過ぎたら ``lost`` に出す
- 単位は呼び出し側で揃える（ピクセルでも割合でもよい）。距離は顔の大きさで割るので、単位に依らない
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    """顔の箱。``x, y`` は左上、``w, h`` は幅と高さ。"""

    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def center_distance_ratio(a: Box, b: Box) -> float:
    """中心の距離を、顔の大きさ（箱の面積の平方根の大きい方）で割ったもの。"""
    size = max(math.sqrt(a.area), math.sqrt(b.area))
    if size <= 0:
        return math.inf
    return math.hypot(a.cx - b.cx, a.cy - b.cy) / size


@dataclass(frozen=True)
class TrackedFace:
    track_id: int
    box: Box
    """最後に検出された箱（見失っている間は、そのときの箱のまま）。"""
    hits: int
    last_seen: float
    visible: bool
    """このフレームで検出されたか。"""


@dataclass(frozen=True)
class TrackerUpdate:
    faces: tuple[TrackedFace, ...]
    """報告してよい顔（``min_hits`` 以上、いまのフレームで映っているもの）。"""
    lost: tuple[int, ...]
    """このフレームで、見失った猶予が切れた（報告済みの）``track_id``。"""


@dataclass
class _Track:
    track_id: int
    box: Box
    hits: int
    last_seen: float
    visible: bool = True
    reported: bool = False


class FaceTracker:
    def __init__(
        self,
        *,
        iou_min: float = 0.3,
        center_dist_max: float = 0.6,
        min_hits: int = 2,
        max_age_s: float = 1.0,
    ) -> None:
        self._iou_min = iou_min
        self._dist_max = center_dist_max
        self._min_hits = min_hits
        self._max_age = max_age_s
        self._tracks: list[_Track] = []
        self._next_id = 1

    def update(self, boxes: list[Box], now: float) -> TrackerUpdate:
        """1 フレーム分の検出結果で更新する。"""
        # 期限切れを先に片付ける（結び付けると last_seen が更新され、期限切れの人がよみがえるため）
        lost: list[int] = []
        fresh: list[_Track] = []
        for t in self._tracks:
            if now - t.last_seen > self._max_age:
                if t.reported:
                    lost.append(t.track_id)
            else:
                fresh.append(t)
        self._tracks = fresh

        pairs: list[tuple[float, int, int]] = []  # (小さいほど良い, track, box)
        for ti, t in enumerate(self._tracks):
            for bi, b in enumerate(boxes):
                score = self._match_cost(t.box, b)
                if score is not None:
                    pairs.append((score, ti, bi))
        pairs.sort()
        used_t: set[int] = set()
        used_b: set[int] = set()
        for _, ti, bi in pairs:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            t = self._tracks[ti]
            t.box, t.hits, t.last_seen, t.visible = boxes[bi], t.hits + 1, now, True

        for ti, t in enumerate(self._tracks):
            if ti not in used_t:
                t.visible = False
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                self._tracks.append(_Track(self._next_id, b, 1, now))
                self._next_id += 1

        # 映らなかった未確認のトラックは、黙って消す（猶予の間に待つのは、確認済みだけ）
        self._tracks = [t for t in self._tracks if t.visible or t.hits >= self._min_hits]

        faces: list[TrackedFace] = []
        for t in self._tracks:
            if t.hits >= self._min_hits:
                t.reported = True
                if t.visible:
                    faces.append(TrackedFace(t.track_id, t.box, t.hits, t.last_seen, True))
        return TrackerUpdate(tuple(faces), tuple(lost))

    def _match_cost(self, prev: Box, new: Box) -> float | None:
        """結べるなら、小さいほど良いコスト。結べないなら None。"""
        overlap = iou(prev, new)
        if overlap >= self._iou_min:
            return 1.0 - overlap  # 重なりで結べるものを、距離で結ぶものより優先（0〜1 未満）
        dist = center_distance_ratio(prev, new)
        if dist <= self._dist_max:
            return 1.0 + dist
        return None

    @property
    def active(self) -> int:
        """いま追っているトラックの数（報告前のものも含む）。"""
        return len(self._tracks)


__all__ = [
    "Box",
    "FaceTracker",
    "TrackedFace",
    "TrackerUpdate",
    "center_distance_ratio",
    "iou",
]

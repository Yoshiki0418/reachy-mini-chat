"""視線（アイコンタクト）の判定（#43）。旧 ``robot/gaze.py`` の判定を、純粋関数にしたもの。

真の視線ではなく、「顔が正面向き（鼻が両目の中点付近）× 十分近い × 画面中央寄り」で近似する。
ロボットは相手の方へ頭を向けるので、相手がこちらを見れば、正面・中央・大きめの顔が映る、という前提。
しきい値は :class:`~reachy_front.core.settings.EyeContactSettings`（旧実装と同じ値・同じ環境変数名）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.settings import EyeContactSettings
from .tracker import Box

Point = tuple[float, float]


@dataclass(frozen=True)
class FaceBox(Box):
    """顔の箱に、顔の特徴点（ピクセル）をつけたもの。検出器（YuNet）の出力に対応する。"""

    right_eye: Point | None = None
    left_eye: Point | None = None
    nose: Point | None = None


@dataclass(frozen=True)
class GazeMetrics:
    dx: float
    """顔の中心の、画面中央からのずれ（-1〜1、右が正）。"""
    dy: float
    face_frac: float
    """顔幅 / 画面幅。"""
    nose_ratio: float | None = None
    """|鼻 - 両目の中点| / 両目の間隔（左右の正面度）。特徴点がなければ None。"""
    level: float | None = None
    """両目の高さのズレ / 両目の間隔（傾き）。"""
    vert: float | None = None
    """(鼻 - 両目の中点の高さ) / 両目の間隔（鼻が目より下にある度合い。上下の向き）。"""


def measure(face: FaceBox | Box, frame_w: float, frame_h: float) -> GazeMetrics:
    """顔の箱から、判定に使う量を求める（旧 ``_analyze`` と同じ式）。"""
    right = getattr(face, "right_eye", None)
    left = getattr(face, "left_eye", None)
    nose = getattr(face, "nose", None)

    cx, cy = face.cx, face.cy
    eye_mid: Point | None = None
    if right is not None and left is not None:
        eye_mid = ((right[0] + left[0]) / 2, (right[1] + left[1]) / 2)
        if 0 <= eye_mid[0] <= frame_w and 0 <= eye_mid[1] <= frame_h:
            cx, cy = eye_mid  # 顔の中心は、両目の中点を使う（画面外なら箱の中心）
    dx = (cx - frame_w / 2) / (frame_w / 2)
    dy = (cy - frame_h / 2) / (frame_h / 2)
    face_frac = face.w / frame_w

    nose_ratio = level = vert = None
    if right is not None and left is not None and nose is not None and eye_mid is not None:
        eye_dist = math.hypot(left[0] - right[0], left[1] - right[1])
        if eye_dist > 1.0:
            nose_ratio = abs(nose[0] - eye_mid[0]) / eye_dist
            level = abs(right[1] - left[1]) / eye_dist
            vert = (nose[1] - eye_mid[1]) / eye_dist
    return GazeMetrics(dx, dy, face_frac, nose_ratio, level, vert)


def is_frontal(m: GazeMetrics, s: EyeContactSettings) -> bool:
    """顔が正面向きか（左右・傾き・上下）。特徴点が足りなければ False。"""
    if m.nose_ratio is None or m.level is None or m.vert is None:
        return False
    return (
        m.nose_ratio < s.frontal_max
        and m.level < s.level_max
        and s.vert_min <= m.vert <= s.vert_max
    )


def is_eye_contact(m: GazeMetrics, s: EyeContactSettings) -> bool:
    """この 1 フレームで、こちらを見ているか（「生」の判定。継続と解除は :mod:`.eye_contact`）。"""
    return (
        is_frontal(m, s)
        and m.face_frac >= s.face_min_frac
        and abs(m.dx) < s.center_max
        and abs(m.dy) < s.center_max
    )


__all__ = ["FaceBox", "GazeMetrics", "Point", "is_eye_contact", "is_frontal", "measure"]

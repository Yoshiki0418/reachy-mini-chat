"""ExpressionPlanner: 文ごとの感情タグ → 動き（設計書 §3.1・M8）。

LLM のツール呼び出しに頼らず、サーバーが文に付けた感情（``sentence.emotion``）から、ロボットが
自分で動きを決める。判断（感情→動き）は純粋な表（:class:`ExpressionConfig`）、実行は
:class:`ExpressionPlayer`。

- 動きは「キーフレームの並び」。最後は必ず中立へ戻す（姿勢を残さない）
- 感情と動きの対応は設定（辞書／YAML）で差し替えられる。未知の感情・``neutral`` は動かさない
- 文の**再生開始**（:class:`~reachy_front.core.events.SentencePlaybackStarted`）に合わせて発火する。
  次の文が始まったら前の動きを打ち切る。割り込み（BargeIn）・ターンの中断でも止めて中立へ戻す
- ロボットが動かせない・失敗しても、会話は止めない（例外は握りつぶして記録だけ）
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from reachy_protocol.messages import Emotion

from ..core import events as ev
from ..core.bus import EventBus
from ..core.events import Event
from ..io.base import Antennas, HeadPose, RobotIO

log = logging.getLogger(__name__)

_NEUTRAL = HeadPose()


class Keyframe(BaseModel):
    """1 つの目標姿勢と、そこへ動かす時間。回転は度（:class:`~reachy_front.io.base.HeadPose`）。"""

    model_config = ConfigDict(frozen=True)

    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    z_mm: float = 0.0
    antennas: tuple[float, float] = (0.0, 0.0)
    duration_s: float = Field(default=0.25, gt=0, le=3.0)

    @property
    def head(self) -> HeadPose:
        return HeadPose(roll=self.roll, pitch=self.pitch, yaw=self.yaw, z_mm=self.z_mm)


class Gesture(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    keyframes: tuple[Keyframe, ...] = Field(min_length=1, max_length=12)
    return_s: float = Field(default=0.3, gt=0, le=3.0)
    """最後に中立へ戻す時間。"""

    @property
    def total_s(self) -> float:
        return sum(k.duration_s for k in self.keyframes) + self.return_s


def _g(name: str, *frames: Keyframe) -> Gesture:
    return Gesture(name=name, keyframes=frames)


DEFAULT_GESTURES: dict[str, Gesture] = {
    "happy": _g(
        "happy",
        Keyframe(pitch=-6, antennas=(35, 35), duration_s=0.2),
        Keyframe(pitch=4, antennas=(15, 15), duration_s=0.2),
        Keyframe(pitch=-4, antennas=(35, 35), duration_s=0.2),
    ),
    "surprised": _g(
        "surprised",
        Keyframe(pitch=-10, z_mm=6, antennas=(55, 55), duration_s=0.15),
        Keyframe(pitch=-6, z_mm=4, antennas=(45, 45), duration_s=0.4),
    ),
    "thinking": _g(
        "thinking",
        Keyframe(roll=8, yaw=10, pitch=-6, antennas=(20, -10), duration_s=0.45),
        Keyframe(roll=8, yaw=10, pitch=-6, antennas=(20, -10), duration_s=0.5),
    ),
    "sad": _g(
        "sad",
        Keyframe(pitch=12, antennas=(-25, -25), duration_s=0.5),
        Keyframe(pitch=12, antennas=(-25, -25), duration_s=0.4),
    ),
    "shy": _g(
        "shy",
        Keyframe(roll=-8, yaw=-12, pitch=8, antennas=(-10, -10), duration_s=0.35),
        Keyframe(roll=-8, yaw=-12, pitch=8, antennas=(-10, -10), duration_s=0.4),
    ),
    "proud": _g(
        "proud",
        Keyframe(pitch=-8, z_mm=5, antennas=(40, 40), duration_s=0.3),
        Keyframe(pitch=-8, z_mm=5, antennas=(40, 40), duration_s=0.5),
    ),
}


class ExpressionConfig(BaseModel):
    """感情 → 動きの表。``gestures`` に無い感情（``neutral`` を含む）は動かさない。"""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    gestures: dict[str, Gesture] = Field(default_factory=lambda: dict(DEFAULT_GESTURES))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpressionConfig:
        """``{"enabled": true, "gestures": {"happy": {"keyframes": [...]}}}``。名前は省略できる。

        ``gestures`` は既定の表への**上書き**（書いた感情だけ差し替え。空の動き ``[]`` で、その感情は無効）。
        """
        merged: dict[str, Gesture] = dict(DEFAULT_GESTURES)
        for emotion, raw in (data.get("gestures") or {}).items():
            if raw in (None, [], {}) or (isinstance(raw, dict) and not raw.get("keyframes")):
                merged.pop(str(emotion), None)
                continue
            body = dict(raw)
            body.setdefault("name", str(emotion))
            merged[str(emotion)] = Gesture.model_validate(body)
        return cls(enabled=bool(data.get("enabled", True)), gestures=merged)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExpressionConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


class ExpressionPlanner:
    """感情 → 動き。純粋（状態を持たない）。"""

    def __init__(self, config: ExpressionConfig | None = None) -> None:
        self._cfg = config or ExpressionConfig()

    def plan(self, emotion: Emotion | str) -> Gesture | None:
        if not self._cfg.enabled or emotion == "neutral":
            return None
        return self._cfg.gestures.get(emotion)


class ExpressionPlayer:
    """文の再生開始で、その感情の動きを出す。新しい文・割り込みで前の動きを打ち切る。"""

    def __init__(
        self,
        io: RobotIO,
        bus: EventBus,
        planner: ExpressionPlanner | None = None,
    ) -> None:
        self._io = io
        self._bus = bus
        self._planner = planner or ExpressionPlanner()
        self._task: asyncio.Task[None] | None = None
        self._turn_id: str | None = None
        self._cleanups: set[asyncio.Task[None]] = set()

    @property
    def playing(self) -> bool:
        return self._task is not None and not self._task.done()

    def attach(self) -> None:
        self._bus.subscribe(Event, self._on_event, name="expression")

    async def close(self) -> None:
        await self._cancel()
        if self._cleanups:  # 割り込みの後始末（中立へ戻す）も、終わるまで待つ
            await asyncio.gather(*self._cleanups, return_exceptions=True)

    def _on_event(self, event: Event) -> None:
        match event:
            case ev.SentencePlaybackStarted():
                self._start(event)
            case ev.BargeIn() | ev.RobotSpeechEnded():
                if self.playing and self._relevant(event.turn_id):
                    self._spawn_cancel()
            case ev.TurnEnded() if event.cancelled:
                if self.playing and self._relevant(event.turn_id):
                    self._spawn_cancel()
            case _:
                pass

    def _relevant(self, turn_id: str | None) -> bool:
        return turn_id is None or turn_id == self._turn_id

    def _start(self, event: ev.SentencePlaybackStarted) -> None:
        gesture = self._planner.plan(event.emotion)
        was_playing = self.playing
        if self._task is not None and was_playing:
            self._task.cancel()  # 新しい文が始まった。前の動きは打ち切る
        self._turn_id = event.turn_id
        loop = asyncio.get_running_loop()
        if gesture is not None:
            self._task = loop.create_task(self._run(gesture))  # 前の姿勢から、そのまま次へ
        elif was_playing:
            self._task = loop.create_task(self._to_neutral())  # 動かさない文。途中の姿勢は戻す

    def _spawn_cancel(self) -> None:
        """動いている動きを**いま**打ち切る（同じバッチの次の文に取られないよう、その場で外す）。"""
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            cleanup = asyncio.get_running_loop().create_task(self._reset_after(task))
            self._cleanups.add(cleanup)
            cleanup.add_done_callback(self._cleanups.discard)

    async def _cancel(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await self._reset_after(task)

    async def _reset_after(self, task: asyncio.Task[None]) -> None:
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        if self._task is None:  # そのあいだに新しい文が始まっていたら、その動きを邪魔しない
            await self._to_neutral()

    async def _run(self, gesture: Gesture) -> None:
        try:
            for k in gesture.keyframes:
                await self._io.goto_pose(k.head, k.antennas, k.duration_s)
            await self._io.goto_pose(_NEUTRAL, _ZERO, gesture.return_s)
        except Exception:
            log.warning("感情の動きに失敗（会話は続ける）: %s", gesture.name, exc_info=True)
            await self._to_neutral()  # 途中の姿勢を残さない（これも失敗したら諦める）

    async def _to_neutral(self) -> None:
        with contextlib.suppress(Exception):
            await self._io.goto_pose(_NEUTRAL, _ZERO, 0.25)


_ZERO: Antennas = (0.0, 0.0)

__all__ = [
    "DEFAULT_GESTURES",
    "ExpressionConfig",
    "ExpressionPlanner",
    "ExpressionPlayer",
    "Gesture",
    "Keyframe",
]

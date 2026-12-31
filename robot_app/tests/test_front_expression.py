"""ExpressionPlanner: 感情 → 動き。表（純粋）と、文の再生開始に合わせた実行。"""

from __future__ import annotations

import asyncio

import pytest
import yaml
from pydantic import ValidationError

from reachy_front.core import EventBus
from reachy_front.core import events as ev
from reachy_front.expression import (
    ExpressionConfig,
    ExpressionPlanner,
    ExpressionPlayer,
    Gesture,
    Keyframe,
)
from reachy_front.expression.planner import DEFAULT_GESTURES
from reachy_front.io import FakeRobotIO, HeadPose
from reachy_front.io.fake import GotoPose
from reachy_protocol.messages import Emotion

EMOTIONS: list[Emotion] = ["neutral", "happy", "surprised", "thinking", "sad", "shy", "proud"]


# ---- 表（純粋） -------------------------------------------------------------------------------


@pytest.mark.parametrize("emotion", [e for e in EMOTIONS if e != "neutral"])
def test_every_emotion_except_neutral_has_a_default_gesture(emotion: Emotion) -> None:
    g = ExpressionPlanner().plan(emotion)
    assert g is not None
    assert g.total_s < 3.0  # 1 文の間に収まる短さ


def test_neutral_and_unknown_emotions_do_not_move() -> None:
    p = ExpressionPlanner()
    assert p.plan("neutral") is None
    assert p.plan("angry") is None


def test_disabled_config_never_moves() -> None:
    assert ExpressionPlanner(ExpressionConfig(enabled=False)).plan("happy") is None


def test_default_gestures_cover_exactly_the_non_neutral_emotions() -> None:
    assert set(DEFAULT_GESTURES) == {e for e in EMOTIONS if e != "neutral"}


def test_config_overrides_one_emotion_and_keeps_the_rest() -> None:
    cfg = ExpressionConfig.from_dict(
        {"gestures": {"happy": {"keyframes": [{"pitch": -20, "duration_s": 0.1}]}}}
    )
    happy = ExpressionPlanner(cfg).plan("happy")
    assert happy is not None
    assert happy.name == "happy"
    assert happy.keyframes == (Keyframe(pitch=-20, duration_s=0.1),)
    assert ExpressionPlanner(cfg).plan("sad") == DEFAULT_GESTURES["sad"]


def test_config_can_disable_one_emotion_with_an_empty_gesture() -> None:
    cfg = ExpressionConfig.from_dict({"gestures": {"sad": []}})
    assert ExpressionPlanner(cfg).plan("sad") is None
    assert ExpressionPlanner(cfg).plan("happy") is not None


def test_config_loads_from_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    f = tmp_path / "expr.yaml"
    f.write_text(
        yaml.safe_dump({"gestures": {"shy": {"keyframes": [{"yaw": -5, "duration_s": 0.2}]}}}),
        encoding="utf-8",
    )
    g = ExpressionPlanner(ExpressionConfig.from_yaml(f)).plan("shy")
    assert g is not None
    assert g.keyframes[0].yaw == -5


@pytest.mark.parametrize(
    "bad",
    [
        {"gestures": {"happy": {"keyframes": [{"duration_s": 0}]}}},
        {"gestures": {"happy": {"keyframes": [{"duration_s": 99}]}}},
        {"gestures": {"happy": {"keyframes": [{"duration_s": 0.1}] * 13}}},
    ],
)
def test_invalid_gestures_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ExpressionConfig.from_dict(bad)


def test_gesture_needs_at_least_one_keyframe() -> None:
    with pytest.raises(ValidationError):
        Gesture(name="x", keyframes=())


# ---- 実行 -------------------------------------------------------------------------------------


class _SlowIO(FakeRobotIO):
    """goto_pose が ``duration_s`` の 1/10 だけ実際に待つ（途中で打ち切れるように）。"""

    async def goto_pose(self, head, antennas=(0.0, 0.0), duration_s=0.3):  # type: ignore[no-untyped-def]
        await super().goto_pose(head, antennas, duration_s)
        await asyncio.sleep(duration_s / 10)


def _poses(io: FakeRobotIO) -> list[GotoPose]:
    return [c for c in io.commands if isinstance(c, GotoPose)]


async def _idle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _started(idx: int, emotion: Emotion, turn_id: str = "t1") -> ev.SentencePlaybackStarted:
    return ev.SentencePlaybackStarted(turn_id=turn_id, idx=idx, emotion=emotion)


async def _setup(io: FakeRobotIO) -> tuple[EventBus, ExpressionPlayer]:
    bus = EventBus()
    player = ExpressionPlayer(io, bus)
    player.attach()
    return bus, player


async def test_happy_sentence_plays_its_keyframes_then_returns_to_neutral() -> None:
    io = FakeRobotIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "happy"))
    await bus.drain()
    await asyncio.sleep(0.05)
    g = DEFAULT_GESTURES["happy"]
    poses = _poses(io)
    assert len(poses) == len(g.keyframes) + 1
    assert poses[0].head == g.keyframes[0].head
    assert poses[-1].head == HeadPose()
    assert poses[-1].antennas == (0.0, 0.0)
    assert not player.playing
    await player.close()


async def test_neutral_sentence_does_not_move() -> None:
    io = FakeRobotIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "neutral"))
    await bus.drain()
    await _idle()
    assert _poses(io) == []
    await player.close()


async def test_a_new_sentence_cuts_the_previous_gesture_short() -> None:
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(_started(1, "happy"))
    await bus.drain()
    await asyncio.sleep(0.3)
    heads = [p.head for p in _poses(io)]
    # sad は最後まで再生されない（中立へ戻る動きが途中に入らず、happy が続く）
    assert DEFAULT_GESTURES["happy"].keyframes[0].head in heads
    sad = DEFAULT_GESTURES["sad"]
    assert sad.keyframes[0].head in heads  # 始まってはいた
    assert heads.index(DEFAULT_GESTURES["happy"].keyframes[0].head) == 1  # 2 つ目を待たず切り替え
    assert heads[-1] == HeadPose()
    await player.close()


async def test_a_neutral_sentence_after_a_gesture_returns_to_neutral() -> None:
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(_started(1, "neutral"))
    await bus.drain()
    await asyncio.sleep(0.2)
    assert _poses(io)[-1].head == HeadPose()
    assert not player.playing
    await player.close()


async def test_barge_in_stops_the_gesture_and_returns_to_neutral() -> None:
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    assert player.playing
    bus.publish(ev.BargeIn(turn_id="t1"))
    await bus.drain()
    await asyncio.sleep(0.1)
    assert not player.playing
    assert _poses(io)[-1].head == HeadPose()
    n = len(_poses(io))
    await asyncio.sleep(0.4)
    assert len(_poses(io)) == n  # 打ち切った後は動かない
    await player.close()


async def test_barge_in_of_another_turn_is_ignored() -> None:
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad", turn_id="t1"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(ev.BargeIn(turn_id="other"))
    await bus.drain()
    await _idle()
    assert player.playing
    await player.close()


async def test_cancelled_turn_stops_the_gesture() -> None:
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(ev.TurnEnded(turn_id="t1", cancelled=True))
    await bus.drain()
    await asyncio.sleep(0.1)
    assert not player.playing
    await player.close()


async def test_a_failing_robot_does_not_break_the_player() -> None:
    class _Broken(FakeRobotIO):
        async def goto_pose(self, head, antennas=(0.0, 0.0), duration_s=0.3):  # type: ignore[no-untyped-def]
            raise RuntimeError("モーターが応答しない")

    io = _Broken()
    bus, player = await _setup(io)
    bus.publish(_started(0, "happy"))
    await bus.drain()
    await asyncio.sleep(0.05)
    assert not player.playing
    bus.publish(_started(1, "happy"))  # 次の文でも落ちない
    await bus.drain()
    await asyncio.sleep(0.05)
    await player.close()


async def test_barge_in_followed_by_a_new_sentence_in_the_same_batch_keeps_the_new_gesture() -> (
    None
):
    io = _SlowIO()
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(ev.BargeIn(turn_id="t1"))
    bus.publish(_started(0, "happy", turn_id="t2"))  # 同じバッチ
    await bus.drain()
    await asyncio.sleep(0.01)
    assert player.playing  # 新しい文の動きは生きている
    await asyncio.sleep(0.4)
    heads = [p.head for p in _poses(io)]
    happy = DEFAULT_GESTURES["happy"].keyframes
    assert all(k.head in heads for k in happy)  # 最後まで再生された
    assert heads[-1] == HeadPose()
    await player.close()


async def test_a_failure_midway_returns_to_neutral() -> None:
    class _FailsOnSecond(FakeRobotIO):
        async def goto_pose(self, head, antennas=(0.0, 0.0), duration_s=0.3):  # type: ignore[no-untyped-def]
            n = len(_poses(self))
            await super().goto_pose(head, antennas, duration_s)
            if n == 1:
                raise RuntimeError("一過性のエラー")

    io = _FailsOnSecond()
    bus, player = await _setup(io)
    bus.publish(_started(0, "happy"))
    await bus.drain()
    await asyncio.sleep(0.05)
    assert _poses(io)[-1].head == HeadPose()  # 途中で失敗しても、表情を残さない
    await player.close()


async def test_close_waits_for_the_interruption_cleanup() -> None:
    class _Finishing(_SlowIO):
        """動かし終えた回数（途中で打ち切られたものは数えない）。"""

        finished: list[HeadPose]

        async def goto_pose(self, head, antennas=(0.0, 0.0), duration_s=0.3):  # type: ignore[no-untyped-def]
            await super().goto_pose(head, antennas, duration_s)
            self.finished.append(head)

    io = _Finishing()
    io.finished = []
    bus, player = await _setup(io)
    bus.publish(_started(0, "sad"))
    await bus.drain()
    await asyncio.sleep(0.03)
    bus.publish(ev.BargeIn(turn_id="t1"))
    await bus.drain()
    await player.close()  # 後始末（中立へ戻す）が終わってから返る
    assert io.finished[-1] == HeadPose()

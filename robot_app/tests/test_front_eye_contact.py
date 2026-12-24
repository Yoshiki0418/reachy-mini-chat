"""視線（アイコンタクト）の判定（#43）。旧 robot/gaze.py と同じしきい値で、同じ判定になる。"""

from __future__ import annotations

import math
import random

import pytest

from reachy_front.core import EventBus, ManualClock
from reachy_front.core import events as ev
from reachy_front.core.settings import EyeContactSettings
from reachy_front.perception import (
    EyeContactTracker,
    FaceBox,
    UtteranceGazeMeter,
    is_eye_contact,
    is_frontal,
    measure,
)
from reachy_front.perception.tracker import Box

S = EyeContactSettings()  # pyright: ignore[reportCallIssue]  # 旧実装の既定値
W, H = 640, 480


def make_face(
    cx: float = 320,
    cy: float = 240,
    width: float = 120,
    *,
    eye_dist: float = 50,
    nose_dx: float = 0,
    nose_below: float = 0.7,  # 両目の間隔に対する、鼻の下がり
    tilt: float = 0,
) -> FaceBox:
    r = (cx - eye_dist / 2, cy - tilt * eye_dist / 2)
    lft = (cx + eye_dist / 2, cy + tilt * eye_dist / 2)
    nose = (cx + nose_dx * eye_dist, cy + nose_below * eye_dist)
    return FaceBox(cx - width / 2, cy - width / 2, width, width, r, lft, nose)


def legacy_eye_contact(face: FaceBox, w: float, h: float) -> bool:
    """旧 ``GazeTracker._analyze`` と ``_run`` の判定を、そのまま写したもの（照合用）。"""
    assert face.right_eye and face.left_eye and face.nose
    (rex, rey), (lex, ley), (nx, ny) = face.right_eye, face.left_eye, face.nose
    cx, cy = (rex + lex) / 2, (rey + ley) / 2
    if not (0 <= cx <= w and 0 <= cy <= h):
        cx, cy = face.x + face.w / 2, face.y + face.h / 2
    dx, dy = (cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2)
    eye_dist = math.hypot(lex - rex, ley - rey)
    frontal = False
    if eye_dist > 1.0:
        frontal = (
            abs(nx - cx) / eye_dist < 0.35
            and abs(rey - ley) / eye_dist < 0.35
            and 0.15 <= (ny - cy) / eye_dist <= 1.6
        )
    return frontal and face.w / w >= 0.14 and abs(dx) < 0.35 and abs(dy) < 0.35


# ---------------------------------------------------------------- 判定


def test_a_face_looking_straight_at_the_camera_is_eye_contact() -> None:
    assert is_eye_contact(measure(make_face(), W, H), S)


@pytest.mark.parametrize(
    ("kwargs", "why"),
    [
        ({"nose_dx": 0.5}, "横を向いている"),
        ({"tilt": 0.5}, "首を傾けている"),
        ({"nose_below": 0.05}, "下を向いている（鼻が目に近い）"),
        ({"nose_below": 1.9}, "上を向きすぎ"),
        ({"width": 60}, "遠い（顔が小さい）"),
        ({"cx": 600}, "画面の端"),
        ({"cy": 440}, "画面の下の端"),
    ],
)
def test_conservative_cases_are_not_eye_contact(kwargs: dict[str, float], why: str) -> None:
    assert not is_eye_contact(measure(make_face(**kwargs), W, H), S), why


def test_thresholds_are_the_legacy_ones_and_boundaries_match() -> None:
    assert (S.frontal_max, S.level_max, S.face_min_frac, S.center_max) == (0.35, 0.35, 0.14, 0.35)
    assert (S.vert_min, S.vert_max, S.grace_s) == (0.15, 1.6, 0.4)
    assert is_frontal(measure(make_face(nose_below=0.15), W, H), S)  # 下限は含む
    assert is_frontal(measure(make_face(nose_below=1.6), W, H), S)  # 上限は含む
    assert not is_frontal(measure(make_face(nose_dx=0.35), W, H), S)  # 左右は未満


def test_face_without_landmarks_is_never_eye_contact() -> None:
    m = measure(Box(260, 180, 120, 120), W, H)
    assert m.nose_ratio is None and not is_frontal(m, S) and not is_eye_contact(m, S)


def test_tiny_eye_distance_is_not_frontal() -> None:
    assert not is_frontal(measure(make_face(eye_dist=0.5), W, H), S)


def test_eye_midpoint_outside_the_frame_falls_back_to_the_box_center() -> None:
    face = FaceBox(200, 100, 120, 120, (-50, -50), (-30, -50), (-40, -20))
    m = measure(face, W, H)
    assert m.dx == pytest.approx((260 - W / 2) / (W / 2))


def test_matches_the_legacy_judgement_on_many_random_faces() -> None:
    rng = random.Random(0)
    agree_true = 0
    for _ in range(3000):
        face = make_face(
            cx=rng.uniform(W * 0.1, W * 0.9),
            cy=rng.uniform(H * 0.1, H * 0.9),
            width=rng.uniform(40, 300),
            eye_dist=rng.uniform(0.2, 120),
            nose_dx=rng.uniform(-0.6, 0.6),
            nose_below=rng.uniform(-0.2, 2.0),
            tilt=rng.uniform(-0.6, 0.6),
        )
        expected = legacy_eye_contact(face, W, H)
        assert is_eye_contact(measure(face, W, H), S) == expected
        agree_true += expected
    assert agree_true > 50  # 本当に「見ている」ケースも十分に含まれている


# ---------------------------------------------------------------- 継続と解除


def changes(events: list[ev.EyeContactChanged]) -> list[tuple[int, bool]]:
    return [(e.track_id, e.active) for e in events]


def test_eye_contact_starts_and_ends_after_the_grace_period() -> None:
    t = EyeContactTracker(grace_s=0.4)
    assert changes(t.update({1: True}, 0.0)) == [(1, True)]
    assert t.update({1: True}, 0.1) == []
    assert t.duration(1, 0.3) == pytest.approx(0.3)
    assert t.update({1: False}, 0.4) == []  # 生が途切れても、猶予の間は続く
    assert t.active(1, 0.5) and not t.active(1, 0.6)
    assert changes(t.update({1: False}, 0.6)) == [(1, False)]
    assert t.duration(1, 0.7) == 0.0


def test_a_blink_inside_the_grace_does_not_restart_the_duration() -> None:
    t = EyeContactTracker(grace_s=0.4)
    t.update({1: True}, 0.0)
    t.update({1: False}, 0.2)
    t.update({1: True}, 0.3)
    assert t.duration(1, 0.5) == pytest.approx(
        0.5
    )  # 0.0 から続いている（途切れて数え直しにならない）


def test_returning_after_the_grace_is_a_new_episode_even_without_frames_in_between() -> None:
    t = EyeContactTracker(grace_s=0.4)
    t.update({1: True}, 0.0)
    out = t.update({1: True}, 2.0)  # 2 秒、フレームが来なかった（旧実装と同じく新しい開始）
    assert changes(out) == [(1, False), (1, True)]
    assert t.duration(1, 2.3) == pytest.approx(0.3)


def test_each_track_has_its_own_eye_contact() -> None:
    t = EyeContactTracker(grace_s=0.4)
    for i in range(11):  # 0.0〜1.0 秒、0.1 秒ごと
        t.update({1: True, 2: i >= 5}, i * 0.1)
    assert t.active(1, 1.0) and t.active(2, 1.0)
    assert t.duration(1, 1.0) == pytest.approx(1.0) and t.duration(2, 1.0) == pytest.approx(0.5)
    t.update({2: True}, 1.1)  # 1 は映らなくなった
    t.update({2: True}, 1.6)
    assert not t.active(1, 1.6) and t.active(2, 1.6)


def test_track_that_disappears_gets_a_release_after_the_grace() -> None:
    t = EyeContactTracker(grace_s=0.4)
    t.update({1: True}, 0.0)
    assert changes(t.update({}, 0.5)) == [(1, False)]
    assert t.update({}, 0.6) == []  # 二度は出さない


def test_forget_releases_an_active_track_immediately() -> None:
    t = EyeContactTracker()
    t.update({1: True}, 0.0)
    assert changes(t.forget(1)) == [(1, False)]
    assert t.forget(1) == [] and t.forget(99) == []


# ---------------------------------------------------------------- 発話区間の視線率


async def run_meter(script: list[tuple[float, ev.Event]]) -> UtteranceGazeMeter:
    clock = ManualClock()
    bus = EventBus(clock)
    meter = UtteranceGazeMeter()
    meter.attach(bus)
    for ts, e in script:
        bus.publish(e.model_copy(update={"ts": ts}))
    await bus.drain()
    await bus.close()
    return meter


async def test_ratio_is_the_share_of_the_utterance_with_eye_contact() -> None:
    meter = await run_meter(
        [
            (0.0, ev.SpeechStarted(utt_id="u")),
            (1.0, ev.EyeContactChanged(track_id=1, active=True)),
            (3.0, ev.EyeContactChanged(track_id=1, active=False)),
            (4.0, ev.SpeechEnded(utt_id="u", duration_s=4.0)),
        ]
    )
    assert meter.take("u") == pytest.approx(0.5)  # 4 秒のうち 2 秒
    assert meter.take("u") is None  # 受け取ったら消える


async def test_eye_contact_already_active_when_speech_starts_counts() -> None:
    meter = await run_meter(
        [
            (0.0, ev.EyeContactChanged(track_id=1, active=True)),
            (5.0, ev.SpeechStarted(utt_id="u")),
            (7.0, ev.SpeechEnded(utt_id="u", duration_s=2.0)),
        ]
    )
    assert meter.take("u") == pytest.approx(1.0)


async def test_overlapping_tracks_are_not_double_counted() -> None:
    meter = await run_meter(
        [
            (0.0, ev.SpeechStarted(utt_id="u")),
            (0.0, ev.EyeContactChanged(track_id=1, active=True)),
            (1.0, ev.EyeContactChanged(track_id=2, active=True)),
            (2.0, ev.EyeContactChanged(track_id=1, active=False)),
            (3.0, ev.EyeContactChanged(track_id=2, active=False)),
            (4.0, ev.SpeechEnded(utt_id="u", duration_s=4.0)),
        ]
    )
    assert meter.take("u") == pytest.approx(0.75)  # 誰かが見ていたのは 0〜3 秒


async def test_person_leaving_ends_their_eye_contact() -> None:
    meter = await run_meter(
        [
            (0.0, ev.SpeechStarted(utt_id="u")),
            (0.0, ev.EyeContactChanged(track_id=1, active=True)),
            (1.0, ev.PersonLeft(track_id=1)),
            (2.0, ev.SpeechEnded(utt_id="u", duration_s=2.0)),
        ]
    )
    assert meter.take("u") == pytest.approx(0.5)


async def test_no_eye_contact_is_zero_and_unknown_utterance_is_none() -> None:
    meter = await run_meter(
        [
            (0.0, ev.SpeechStarted(utt_id="u")),
            (2.0, ev.SpeechEnded(utt_id="u", duration_s=2.0)),
            (3.0, ev.SpeechEnded(utt_id="other", duration_s=1.0)),
        ]
    )
    assert meter.take("u") == 0.0 and meter.take("other") is None


async def test_meter_keeps_only_recent_ratios() -> None:
    clock = ManualClock()
    bus = EventBus(clock)
    meter = UtteranceGazeMeter(keep=2)
    meter.attach(bus)
    for i in range(3):
        bus.publish(ev.SpeechStarted(utt_id=f"u{i}").model_copy(update={"ts": i * 2.0}))
        bus.publish(
            ev.SpeechEnded(utt_id=f"u{i}", duration_s=1.0).model_copy(update={"ts": i * 2.0 + 1})
        )
    await bus.drain()
    await bus.close()
    assert meter.take("u0") is None and meter.take("u2") == 0.0

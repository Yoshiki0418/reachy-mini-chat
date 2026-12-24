"""多人数の顔トラッカー（#41）。合成データで確かめる。"""

from __future__ import annotations

import pytest

from reachy_front.core import EventBus, FrontSettings, ManualClock
from reachy_front.core import events as ev
from reachy_front.perception import Box, FaceTracker, FaceTrackingStage, center_distance_ratio, iou


def face(cx: float, cy: float = 240, size: float = 100) -> Box:
    return Box(cx - size / 2, cy - size / 2, size, size)


def ids(update) -> list[int]:
    return sorted(f.track_id for f in update.faces)


# ---------------------------------------------------------------- 幾何


def test_iou_and_center_distance() -> None:
    a = Box(0, 0, 100, 100)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, Box(100, 0, 100, 100)) == 0.0
    assert iou(a, Box(50, 0, 100, 100)) == pytest.approx(1 / 3)
    assert center_distance_ratio(a, Box(50, 0, 100, 100)) == pytest.approx(0.5)
    assert center_distance_ratio(a, Box(0, 0, 0, 0)) == pytest.approx(
        0.707, abs=1e-3
    )  # 面積 0 でも落ちない
    assert center_distance_ratio(Box(0, 0, 0, 0), Box(5, 5, 0, 0)) == float("inf")


# ---------------------------------------------------------------- 追跡


def test_same_face_keeps_its_track_id_while_moving() -> None:
    t = FaceTracker(min_hits=1)
    first = t.update([face(300)], 0.0)
    ids_seen = {first.faces[0].track_id}
    for i in range(1, 10):
        u = t.update([face(300 + i * 15)], i * 0.1)  # ゆっくり横へ動く
        ids_seen |= {f.track_id for f in u.faces}
    assert len(ids_seen) == 1


def test_two_people_get_distinct_ids_and_keep_them() -> None:
    t = FaceTracker(min_hits=1)
    u = t.update([face(150), face(450)], 0.0)
    left, right = sorted(u.faces, key=lambda f: f.box.cx)
    for i in range(1, 6):
        u = t.update([face(450 + i * 5), face(150 - i * 5)], i * 0.1)  # 検出の並びが入れ替わっても
    now_left, now_right = sorted(u.faces, key=lambda f: f.box.cx)
    assert (now_left.track_id, now_right.track_id) == (left.track_id, right.track_id)


def test_crossing_faces_do_not_swap_ids_when_overlap_is_enough() -> None:
    t = FaceTracker(min_hits=1)
    t.update([face(200), face(500)], 0.0)
    a_id, b_id = ids(t.update([face(220), face(480)], 0.1))
    # 近づいてすれ違う（毎フレームの移動は、顔の大きさの半分未満）
    for x in range(240, 340, 20):
        u = t.update([face(x), face(700 - x)], 0.2 + x * 1e-4)
    by_x = {f.track_id: f.box.cx for f in u.faces}
    assert set(by_x) == {a_id, b_id}
    assert by_x[a_id] < by_x[b_id]  # a は左から来た人


def test_small_jump_without_overlap_still_matches_by_center_distance() -> None:
    t = FaceTracker(min_hits=1, iou_min=0.3, center_dist_max=0.6)
    tid = t.update([face(300)], 0.0).faces[0].track_id
    # 1 フレームで顔の幅の 0.9 倍動いた: 重なりはほぼ無いが、中心距離でも結べない（0.9 > 0.6）
    far = t.update([face(300 + 90)], 0.1)
    assert ids(far) != [tid]
    t2 = FaceTracker(min_hits=1, iou_min=0.3, center_dist_max=1.0)
    tid2 = t2.update([face(300)], 0.0).faces[0].track_id
    assert ids(t2.update([face(390)], 0.1)) == [tid2]  # 許容を広げれば同じ顔


# ---------------------------------------------------------------- 確認と見失い


def test_one_frame_false_positive_is_never_reported() -> None:
    t = FaceTracker(min_hits=2)
    assert t.update([face(300)], 0.0).faces == ()
    assert t.update([], 0.1).faces == ()
    assert t.update([face(300)], 0.2).faces == ()  # 続けていないので数え直し（hits は 1 のまま）
    assert t.active == 1


def test_face_is_reported_after_min_hits_consecutive_frames() -> None:
    t = FaceTracker(min_hits=3)
    assert t.update([face(300)], 0.0).faces == ()
    assert t.update([face(300)], 0.1).faces == ()
    assert ids(t.update([face(300)], 0.2)) == [1]


def test_brief_dropout_keeps_the_same_track_id() -> None:
    t = FaceTracker(min_hits=1, max_age_s=1.0)
    tid = t.update([face(300)], 0.0).faces[0].track_id
    mid = t.update([], 0.5)  # 見えない間は報告しない・まだ失っていない
    assert mid.faces == () and mid.lost == ()
    assert ids(t.update([face(305)], 0.9)) == [tid]


def test_track_is_lost_after_max_age_and_a_new_id_is_issued() -> None:
    t = FaceTracker(min_hits=1, max_age_s=1.0)
    tid = t.update([face(300)], 0.0).faces[0].track_id
    assert t.update([], 1.0).lost == ()  # ちょうど猶予いっぱいはまだ待つ
    u = t.update([], 1.2)
    assert u.lost == (tid,)
    assert t.active == 0
    assert t.update([], 2.0).lost == ()  # 二度は出さない
    assert ids(t.update([face(300)], 3.0)) != [
        tid
    ]  # 戻ってきても別の人として扱う（番号は使い回さない）


def test_unconfirmed_track_vanishes_silently() -> None:
    t = FaceTracker(min_hits=3)
    t.update([face(300)], 0.0)
    u = t.update([], 0.1)
    assert u.lost == () and t.active == 0  # 報告していないので、失ったとも言わない


def test_one_detection_goes_to_one_track_only() -> None:
    t = FaceTracker(min_hits=1)
    t.update([face(300), face(330)], 0.0)  # 近い 2 人
    u = t.update([face(315)], 0.1)  # 1 つしか検出されない
    assert len(u.faces) == 1
    assert t.active == 2  # もう片方は、猶予の間は残る


# ---------------------------------------------------------------- 発行


async def test_stage_publishes_normalized_face_tracked_events() -> None:
    clock = ManualClock()
    bus = EventBus(clock)
    seen: list[ev.FaceTracked] = []
    bus.subscribe(ev.FaceTracked, lambda e: seen.append(e))
    stage = FaceTrackingStage(FaceTracker(min_hits=1), bus, clock)
    stage.process([Box(300, 100, 200, 200), Box(900, 500, 100, 100)], 1000, 800)
    await bus.drain()
    await bus.close()
    assert {e.track_id for e in seen} == {1, 2}
    a = next(e for e in seen if e.track_id == 1)
    assert (a.cx, a.cy, a.width_frac) == (pytest.approx(0.4), pytest.approx(0.25), 0.2)


async def test_stage_clamps_boxes_that_stick_out_of_the_frame() -> None:
    clock = ManualClock()
    bus = EventBus(clock)
    seen: list[ev.FaceTracked] = []
    bus.subscribe(ev.FaceTracked, lambda e: seen.append(e))
    FaceTrackingStage(FaceTracker(min_hits=1), bus, clock).process(
        [Box(950, -20, 200, 100)], 1000, 800
    )
    await bus.drain()
    await bus.close()
    assert 0 <= seen[0].cx <= 1 and 0 <= seen[0].cy <= 1


def test_tracker_settings_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("TRACK_IOU_MIN", "TRACK_CENTER_DIST_MAX", "TRACK_MIN_HITS", "TRACK_MAX_AGE_S"):
        monkeypatch.delenv(k, raising=False)
    s = FrontSettings().tracker
    assert (s.iou_min, s.min_hits, s.max_age_s) == (0.3, 2, 1.0)
    monkeypatch.setenv("TRACK_MIN_HITS", "4")
    assert FrontSettings().tracker.min_hits == 4


def test_expired_track_is_not_revived_by_a_detection_on_the_same_update() -> None:
    t = FaceTracker(min_hits=1, max_age_s=1.0)
    tid = t.update([face(300)], 0.0).faces[0].track_id
    assert t.update([], 0.99).lost == ()
    u = t.update([face(300)], 1.01)  # 猶予（1.0 秒）が切れた直後に、同じ場所に顔が映る
    assert u.lost == (tid,)
    assert ids(u) != [tid]  # 期限切れの人の番号を、次の人に渡さない


def test_long_gap_between_frames_also_expires_a_visible_track() -> None:
    t = FaceTracker(min_hits=1, max_age_s=1.0)
    tid = t.update([face(300)], 0.0).faces[0].track_id
    u = t.update([face(300)], 5.0)  # 5 秒フレームが来なかった
    assert u.lost == (tid,) and ids(u) != [tid]

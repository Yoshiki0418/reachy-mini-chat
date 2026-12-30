"""FloorManager（宛先判定）の単体テスト（#57）。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest

from reachy_front.core import EventBus
from reachy_front.core import events as ev
from reachy_front.core.events import Event
from reachy_front.core.settings import FloorSettings
from reachy_front.social.floor import FloorManager, decide
from reachy_front.social.types import FloorOutcome, Utterance
from reachy_front.world import ConversationState, RobotState, TrackState, World, WorldState

NOW = 100.0


def world(*tracks: TrackState, **conv) -> WorldState:
    return WorldState(ts=NOW, tracks=tracks, conversation=ConversationState(**conv))


def person(i: int, *, gazing_for: float | None = None) -> TrackState:
    return TrackState(
        track_id=i,
        status="present",
        eye_contact=gazing_for is not None,
        eye_contact_since=None if gazing_for is None else NOW - gazing_for,
    )


# ---------------------------------------------------------------- 点数のしくみ


def test_name_beats_everything():
    out = decide(
        world(person(1), person(2), person(3)), Utterance("リーチ！", peer_conversation=True)
    )
    assert out == FloorOutcome("respond", ("name_called",))


def test_names_come_from_settings_and_ignore_width_and_case():
    f = FloorSettings(FLOOR_NAMES="ハチ, Hachi")  # pyright: ignore[reportCallIssue]
    assert decide(world(person(1)), Utterance("ＨＡＣＨＩ おいで"), floor=f).decision == "respond"
    assert decide(world(person(1)), Utterance("リーチ おいで"), floor=f).decision != "respond"


@pytest.mark.parametrize(
    "text", ["", "  ", "。。", "えーっと", "うーん", "あー", "んー", "えっと…"]
)
def test_no_content_is_ignored_even_when_staring(text):
    out = decide(world(person(1, gazing_for=5)), Utterance(text, eye_contact_ratio=1.0))
    assert out == FloorOutcome("ignore", ("no_content",))


def test_yes_is_not_a_filler():
    assert (
        decide(world(person(1), last_robot_question=NOW - 2), Utterance("うん")).decision
        == "respond"
    )


def test_gaze_needs_the_minimum_duration():
    short = decide(world(person(1, gazing_for=0.2)), Utterance("これ見て"))
    long = decide(world(person(1, gazing_for=0.6)), Utterance("これ見て"))
    assert "gazing" not in short.reasons and "gazing" in long.reasons


def test_eye_ratio_bands():
    w = world(person(1))
    assert "eye_contact" in decide(w, Utterance("x んー", eye_contact_ratio=0.6)).reasons
    r = decide(w, Utterance("あのさ", eye_contact_ratio=0.3)).reasons
    assert "partial_eye_contact" in r and "eye_contact" not in r
    r = decide(w, Utterance("あのさ", eye_contact_ratio=0.29)).reasons
    assert "partial_eye_contact" not in r


def test_follow_up_window_boundary():
    inside = decide(world(person(1), last_robot_question=NOW - 15.0), Utterance("そう"))
    outside = decide(world(person(1), last_robot_question=NOW - 15.1), Utterance("そう"))
    assert "follow_up_question" in inside.reasons and "follow_up_question" not in outside.reasons


def test_question_follow_up_does_not_stack_with_recent_turn():
    r = decide(
        world(person(1), last_robot_question=NOW - 2, last_turn_ended=NOW - 1), Utterance("そう")
    ).reasons
    assert "follow_up_question" in r and "recent_turn" not in r


def test_peer_conversation_pulls_down_but_not_below_a_name():
    base = decide(
        world(person(1, gazing_for=2), person(2)), Utterance("どう思う", eye_contact_ratio=0.7)
    )
    peer = decide(
        world(person(1, gazing_for=2), person(2)),
        Utterance("どう思う", eye_contact_ratio=0.7, peer_conversation=True),
    )
    assert base.decision == "respond" and peer.decision == "backchannel"


def test_thresholds_are_configurable():
    w = world(person(1))
    u = Utterance("こんにちは")  # 点: one_person 1 + addressing 1 = 2
    assert decide(w, u).decision == "backchannel"
    assert decide(w, u, floor=FloorSettings(FLOOR_RESPOND_AT=2.0)).decision == "respond"  # pyright: ignore[reportCallIssue]
    assert decide(w, u, floor=FloorSettings(FLOOR_BACKCHANNEL_AT=2.5)).decision == "ignore"  # pyright: ignore[reportCallIssue]


def test_decision_is_deterministic_and_pure():
    w = world(person(1, gazing_for=2))
    u = Utterance("これ見て", eye_contact_ratio=0.5)
    assert decide(w, u) == decide(w, u)


# ---------------------------------------------------------------- イベントとの接続


@pytest.fixture
async def bus() -> AsyncIterator[EventBus]:
    b = EventBus()
    yield b
    await b.close()


async def settle(bus: EventBus) -> None:
    await bus.drain(1)
    await asyncio.sleep(0)


async def test_manager_publishes_floor_decided_and_calls_back(bus):
    w = World()
    w.attach(bus)
    seen: list[tuple[str, FloorOutcome]] = []
    gaze: Callable[[str], float | None] = lambda utt_id: 0.9 if utt_id == "u1" else None  # noqa: E731
    fm = FloorManager(w, bus, gaze_ratio=gaze, on_decision=lambda u, o: seen.append((u, o)))
    fm.attach()
    got: list[Event] = []
    bus.subscribe(ev.FloorDecided, got.append)
    bus.publish(ev.PersonEntered(track_id=1))
    bus.publish(ev.SpeechStarted(utt_id="u1", doa_deg=30.0))
    bus.publish(ev.SpeechEnded(utt_id="u1", duration_s=2.0, doa_deg=30.0))
    await settle(bus)
    bus.publish(ev.TranscriptReceived(utt_id="u1", text="今日はいい天気だね"))
    await settle(bus)
    assert [(e.utt_id, e.decision) for e in got if isinstance(e, ev.FloorDecided)] == [
        ("u1", "respond")
    ]
    assert seen[0][0] == "u1" and "eye_contact" in seen[0][1].reasons
    assert w.snapshot().conversation.last_decision == "respond"
    assert w.snapshot().conversation.pending_utt_id is None


async def test_manager_without_gaze_info_does_not_respond_to_a_remark(bus):
    w = World()
    w.attach(bus)
    fm = FloorManager(w, bus)
    fm.attach()
    got: list[Event] = []
    bus.subscribe(ev.FloorDecided, got.append)
    bus.publish(ev.PersonEntered(track_id=1))
    bus.publish(ev.SpeechEnded(utt_id="u2", duration_s=1.0))
    await settle(bus)
    bus.publish(ev.TranscriptReceived(utt_id="u2", text="あー疲れた"))
    await settle(bus)
    assert [e.decision for e in got if isinstance(e, ev.FloorDecided)] == ["ignore"]


def test_gone_speaker_does_not_borrow_a_bystanders_gaze():
    w = world(person(2, gazing_for=2))  # 話者 1 はもういない
    out = decide(w, Utterance("これ見て", speaker_track_id=1))
    assert out.decision == "ignore"
    assert "speaker_gone" in out.reasons and "gazing" not in out.reasons


def test_recent_turn_is_anchored_to_the_end_of_playback():
    # サーバーの応答は 20 秒前に終わったが、音声の再生はたったいま終わった
    w = WorldState(
        ts=NOW,
        tracks=(person(1),),
        conversation=ConversationState(last_turn_ended=NOW - 20),
        robot=RobotState(last_spoke_end=NOW - 1),
    )
    assert "recent_turn" in decide(w, Utterance("まあいっか")).reasons
    old = WorldState(
        ts=NOW,
        tracks=(person(1),),
        conversation=ConversationState(last_turn_ended=NOW - 20),
        robot=RobotState(last_spoke_end=NOW - 19),
    )
    assert "recent_turn" not in decide(old, Utterance("まあいっか")).reasons


def test_question_window_starts_after_the_question_is_spoken():
    # 質問の文は 20 秒前に届いたが、その質問の再生は 1 秒前に終わった
    w = WorldState(
        ts=NOW,
        tracks=(person(1),),
        conversation=ConversationState(
            last_robot_question=NOW - 20, last_question_spoken_end=NOW - 1
        ),
        robot=RobotState(last_spoke_end=NOW - 1),
    )
    out = decide(w, Utterance("はい"))
    assert out.decision == "respond" and "follow_up_question" in out.reasons


def test_unrelated_playback_does_not_revive_an_old_question():
    # 質問は 10 秒前に届き、再生は 7 秒前に終わった。そのあとの別の発話が 1 秒前に終わった
    w = WorldState(
        ts=NOW + 20,
        tracks=(person(1),),
        conversation=ConversationState(
            last_robot_question=NOW - 10, last_question_spoken_end=NOW - 7 + 0.0
        ),
        robot=RobotState(last_spoke_end=NOW + 19),
    )
    assert "follow_up_question" not in decide(w, Utterance("まあいっか")).reasons

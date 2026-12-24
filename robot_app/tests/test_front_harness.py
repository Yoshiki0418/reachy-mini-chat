"""Recorder / Replay（#37）。記録して再生すると同じ判定になる。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reachy_front.core import EventBus, FrontSettings, ManualClock
from reachy_front.core import events as ev
from reachy_front.core.events import Event
from reachy_front.harness import (
    SessionRecorder,
    check_replay,
    diff_decisions,
    load_session,
    load_session_batches,
    prune_sessions,
    replay,
)
from reachy_front.world import World


def make_decider(gaze_min_s: float = 1.0):
    """小さな判断層: 話し終えたとき、1 秒以上こちらを見ている人がいれば respond、いなければ ignore。"""

    def setup(bus: EventBus, clock: ManualClock) -> None:
        world = World()
        world.attach(bus)

        def on_end(e: ev.SpeechEnded) -> None:
            # World の購読より先にこの購読が走らないよう、状況は World から読む
            s = world.snapshot()
            looking = bool(s.gazing(clock.now(), min_s=gaze_min_s))
            bus.publish(
                ev.FloorDecided(
                    utt_id=e.utt_id,
                    decision="respond" if looking else "ignore",
                    reasons=("gaze" if looking else "no-gaze",),
                )
            )

        bus.subscribe(ev.SpeechEnded, on_end, name="decider")

    return setup


async def live_session(path_dir: Path) -> tuple[Path, list[Event]]:
    """実機の代わり: 時計を進めながらイベントを流し、記録する。"""
    clock = ManualClock(100.0)
    bus = EventBus(clock)
    make_decider()(bus, clock)
    rec = SessionRecorder(path_dir)
    path = rec.start(bus)
    assert path is not None

    async def step(e: Event, dt: float = 0.5) -> None:
        clock.advance(dt)
        bus.publish(e)
        await bus.drain()

    await step(ev.FaceTracked(track_id=1, cx=0.5, cy=0.5, width_frac=0.2))
    await step(ev.PersonEntered(track_id=1))
    await step(ev.EyeContactChanged(track_id=1, active=True))
    await step(ev.SpeechStarted(utt_id="u1"), 2.0)
    await step(ev.SpeechEnded(utt_id="u1", duration_s=1.0), 1.0)  # 見ている → respond
    await step(ev.EyeContactChanged(track_id=1, active=False))
    await step(ev.SpeechStarted(utt_id="u2"))
    await step(ev.SpeechEnded(utt_id="u2", duration_s=1.0), 1.0)  # 見ていない → ignore
    await bus.drain()
    rec.stop()
    await bus.close()
    return path, load_session(path)


async def test_recorded_session_replays_to_the_same_decisions(tmp_path: Path) -> None:
    path, events = await live_session(tmp_path)
    decisions = [e for e in events if isinstance(e, ev.FloorDecided)]
    assert [d.decision for d in decisions] == ["respond", "ignore"]

    assert await check_replay(events, make_decider()) == []
    # ファイルから読み直しても同じ
    assert await check_replay(load_session(path), make_decider()) == []


async def test_changed_decision_logic_shows_up_as_a_difference(tmp_path: Path) -> None:
    _, events = await live_session(tmp_path)
    # 「5 秒見続けて初めて respond」に変えると、u1（3 秒見ていた）の判定が変わる
    diffs = await check_replay(events, make_decider(gaze_min_s=5.0))
    assert [d.kind for d in diffs] == ["changed"]
    assert (
        isinstance(diffs[0].recorded, ev.FloorDecided) and diffs[0].recorded.decision == "respond"
    )
    assert isinstance(diffs[0].replayed, ev.FloorDecided) and diffs[0].replayed.decision == "ignore"
    assert "changed" in diffs[0].describe()


async def test_replay_does_not_feed_recorded_decisions_back_in(tmp_path: Path) -> None:
    _, events = await live_session(tmp_path)
    replayed = await replay(events, lambda bus, clock: None)  # 判断層なし
    assert replayed == []  # 記録された判断を、そのまま素通しにしない


def fd(utt: str, decision: str = "respond") -> Event:
    return ev.FloorDecided(utt_id=utt, decision=decision)  # type: ignore[arg-type]


def test_diff_aligns_after_an_insertion() -> None:
    rec = [fd("a"), fd("b"), fd("c")]
    new = [fd("a"), fd("x"), fd("b"), fd("c")]
    diffs = diff_decisions(rec, new)
    assert [(d.kind, d.recorded, d.replayed) for d in diffs] == [("extra", None, new[1])]
    assert [d.kind for d in diff_decisions(new, rec)] == ["missing"]


def test_diff_ignores_ts_and_trace_id() -> None:
    a = fd("a").model_copy(update={"ts": 1.0, "trace_id": "t1"})
    b = fd("a").model_copy(update={"ts": 9.0, "trace_id": "t2"})
    assert diff_decisions([a], [b]) == []


# ---------------------------------------------------------------- 記録ファイル


async def test_recorder_writes_one_jsonl_line_per_event(tmp_path: Path) -> None:
    bus = EventBus(ManualClock())
    rec = SessionRecorder(tmp_path / "sessions")
    path = rec.start(bus)
    assert path is not None and path.parent == tmp_path / "sessions"
    bus.publish(ev.PersonPassedBy(track_id=2))
    bus.publish(ev.TranscriptReceived(utt_id="u", text="こんにちは"))
    await bus.drain()
    rec.stop()
    await bus.close()
    assert rec.count == 2
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    assert [type(e).__name__ for e in load_session(path)] == [
        "PersonPassedBy",
        "TranscriptReceived",
    ]


async def test_recorder_does_not_overwrite_a_session_started_in_the_same_second(
    tmp_path: Path,
) -> None:
    bus = EventBus(ManualClock())
    paths = []
    for _ in range(2):
        rec = SessionRecorder(tmp_path, wall_clock=lambda: 1_700_000_000.0)
        paths.append(rec.start(bus))
        rec.stop()
    await bus.close()
    assert paths[0] != paths[1] and all(p and p.exists() for p in paths)


def test_load_session_skips_a_torn_last_line(tmp_path: Path) -> None:
    good = ev.PersonPassedBy(track_id=1).model_dump_json()
    p = tmp_path / "session-x.jsonl"
    p.write_text(f"{good}\n\n{good}\n" + '{"type": "person_pas', encoding="utf-8")
    assert len(load_session(p)) == 2


def test_prune_removes_only_sessions_past_retention(tmp_path: Path) -> None:
    now = 10_000_000.0
    old = tmp_path / "session-old.jsonl"
    new = tmp_path / "session-new.jsonl"
    other = tmp_path / "keep.txt"
    for f, age_days in ((old, 20), (new, 1), (other, 99)):
        f.write_text("x")
        os.utime(f, (now - age_days * 86400, now - age_days * 86400))
    removed = prune_sessions(tmp_path, 14, now=now)
    assert removed == [old]
    assert not old.exists() and new.exists() and other.exists()


async def test_recorder_start_prunes_old_sessions(tmp_path: Path) -> None:
    old = tmp_path / "session-old.jsonl"
    old.write_text("x")
    os.utime(old, (0, 0))
    bus = EventBus(ManualClock())
    rec = SessionRecorder(tmp_path, retention_days=14)
    rec.start(bus)
    rec.stop()
    await bus.close()
    assert not old.exists()


async def test_recorder_that_cannot_open_does_not_stop_the_robot(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    bus = EventBus(ManualClock())
    rec = SessionRecorder(blocker / "sub")  # ディレクトリを作れない
    assert rec.start(bus) is None
    bus.publish(ev.PersonPassedBy(track_id=1))
    await bus.drain()
    await bus.close()


def test_recording_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("REACHY_RECORD", "REACHY_RECORD_DIR", "REACHY_RECORD_RETENTION_DAYS"):
        monkeypatch.delenv(k, raising=False)
    s = FrontSettings().recording
    assert s.enabled is False and s.retention_days == 14
    monkeypatch.setenv("REACHY_RECORD", "1")
    assert FrontSettings().recording.enabled is True


def test_load_session_survives_a_line_cut_inside_a_multibyte_character(tmp_path: Path) -> None:
    good = ev.PersonPassedBy(track_id=1).model_dump_json().encode()
    torn = ev.TranscriptReceived(utt_id="u", text="こんにちは").model_dump_json().encode()
    cut = torn[: torn.index("ち".encode()) + 1]  # 「ち」の 3 バイトのうち 1 バイトで途切れる
    p = tmp_path / "session-x.jsonl"
    p.write_bytes(good + b"\n" + cut)
    assert len(load_session(p)) == 1


async def test_replay_keeps_events_published_together_together(tmp_path: Path) -> None:
    """SpeechEnded と EyeContactChanged(off) が続けて届くと、ライブでは World が両方を畳み込んでから
    判断層が走る（= ignore）。再生が 1 件ずつ流し切ると respond になってしまう。"""
    clock = ManualClock(100.0)
    bus = EventBus(clock)
    make_decider()(bus, clock)
    rec = SessionRecorder(tmp_path)
    path = rec.start(bus)
    assert path is not None
    for ts, e in (
        (101.0, ev.PersonEntered(track_id=1)),
        (101.5, ev.EyeContactChanged(track_id=1, active=True)),
    ):
        clock.advance(ts - clock.now())
        bus.publish(e)
        await bus.drain()
    clock.advance(3.0)
    bus.publish(ev.SpeechEnded(utt_id="u1", duration_s=1.0))  # 続けて発行する（drain しない）
    bus.publish(ev.EyeContactChanged(track_id=1, active=False))
    await bus.drain()
    rec.stop()
    await bus.close()

    batches = load_session_batches(path)
    decisions = [e for b in batches for e in b if isinstance(e, ev.FloorDecided)]
    assert [d.decision for d in decisions] == ["ignore"]  # ライブの判定
    assert [type(e).__name__ for e in batches[2]][:2] == ["SpeechEnded", "EyeContactChanged"]

    assert await check_replay(batches, make_decider()) == []
    # バッチの情報を捨てて 1 件ずつ流すと、判定がずれる（バッチを残す理由）
    flat = [e for b in batches for e in b]
    assert [d.kind for d in await check_replay(flat, make_decider())] == ["changed"]


def test_load_session_batches_reads_plain_event_lines_as_single_batches(tmp_path: Path) -> None:
    a = ev.PersonPassedBy(track_id=1).model_dump_json()
    p = tmp_path / "session-x.jsonl"
    p.write_text(f"{a}\n{a}\n", encoding="utf-8")
    assert [len(b) for b in load_session_batches(p)] == [1, 1]

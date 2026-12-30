"""InitiativePolicy: 自発発話（設計書 §3.4）。「こちらから声をかけてよいか」。

**タイマーで話しかけない。** 声をかけるのは、きっかけ（入室・持続アイコンタクト・見送り）のときだけ。
判断は純粋関数 :func:`decide`。迷ったら黙る（抑制の条件を多く持ち、1 つでも当たれば黙る）。

- 入室（greet）: 親密度区分で挨拶の戦略を変える。同じ人への入室挨拶は 1 日 1 回、再入室は短い一言。
- 持続アイコンタクト（engage）: ``engage_s`` 以上こちらを見続けている。1 回の見つめにつき 1 回だけ。
- 見送り（see_off）: 一定時間いた、名前のわかる人が帰るとき。

抑制: 無効 / サーバーに繋がっていない / ロボットが話している・応答中 / 相手が話している /
人同士が話している / 同じ人への自発発話から ``min_gap_s`` 未満。
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from ..core import Event, EventBus
from ..core.events import (
    EyeContactChanged,
    FaceTracked,
    PersonEntered,
    PersonLeft,
    ProactiveDecided,
    SentenceReceived,
    TurnEnded,
)
from ..core.settings import ProactiveSettings
from ..world import TrackState, World, WorldState

Kind = Literal["greet", "engage", "see_off"]
TriggerKind = Literal["enter", "gaze", "leave"]
Familiarity = Literal["first_time", "new", "daily", "regular", "long_absence", "returning_today"]

_KIND: dict[TriggerKind, Kind] = {"enter": "greet", "gaze": "engage", "leave": "see_off"}


@dataclass(frozen=True)
class PersonInfo:
    """きっかけの相手について、記憶から引いた材料（呼び出し側が用意する）。"""

    person_id: str
    familiarity: Familiarity
    greeted_today: bool = False
    """今日、入室の挨拶をすでにした。"""


@dataclass(frozen=True)
class Trigger:
    kind: TriggerKind
    track: TrackState | None = None
    """きっかけになった人の追跡の状態（見送りでは、退出する直前の状態）。"""
    person: PersonInfo | None = None
    """同定できていれば。できていなければ None（名前を尋ねる側の戦略になる）。"""
    peer_conversation: bool = False
    """人同士が話している様子。"""
    engaged_this_gaze: bool = False
    """いまの見つめ（同じ追跡・同じ見始め）で、すでに声をかけた。同定の前後や、ほかの人への発話をまたいで有効。"""


@dataclass(frozen=True)
class InitiativeOutcome:
    kind: Kind | None
    """None なら声をかけない。"""
    strategy: str | None = None
    reasons: tuple[str, ...] = ()


def _strategy(trigger: Trigger) -> str:
    p = trigger.person
    if trigger.kind == "enter":
        if p is None:
            return "greet:unknown"
        return "greet:returning_short" if p.greeted_today else f"greet:{p.familiarity}"
    if trigger.kind == "gaze":
        return "engage:unknown" if p is None else f"engage:{p.familiarity}"
    return "see_off:short"


def _silent(*reasons: str) -> InitiativeOutcome:
    return InitiativeOutcome(None, None, reasons)


def decide(
    world: WorldState, trigger: Trigger, *, settings: ProactiveSettings | None = None
) -> InitiativeOutcome:
    cfg = settings or ProactiveSettings()  # pyright: ignore[reportCallIssue]
    now = world.ts
    conv = world.conversation
    if not cfg.enabled:
        return _silent("disabled")
    if not world.robot.server_connected:
        return _silent("server_down")
    if world.robot.speaking:
        return _silent("robot_speaking")
    if conv.active_turn_id is not None:
        return _silent("in_conversation")
    waiting = conv.awaiting_response_since
    if waiting is not None and now - waiting < cfg.response_wait_s:
        return _silent("response_pending")
    if conv.user_speaking:
        return _silent("user_speaking")
    if trigger.peer_conversation:
        return _silent("peer_conversation")

    pid = trigger.person.person_id if trigger.person else None
    last = conv.last_proactive_for(pid)  # この人（名前がなければ誰でも）に最後に話しかけた時刻
    if last is not None and now - last < cfg.min_gap_s:
        return _silent("min_gap")

    t = trigger.track
    if trigger.kind == "gaze":
        if t is None or not t.eye_contact:
            return _silent("not_gazing")
        if t.eye_contact_duration(now) < cfg.engage_s:
            return _silent("gaze_too_short")
        since = t.eye_contact_since
        if trigger.engaged_this_gaze:
            return _silent("already_engaged_this_gaze")
        if last is not None and since is not None and last >= since:
            return _silent("already_engaged_this_gaze")
    elif trigger.kind == "leave":
        if trigger.person is None:
            return _silent("unknown_person")
        stay = now - t.entered_at if t is not None and t.entered_at is not None else 0.0
        if stay < cfg.see_off_min_stay_s:
            return _silent("short_stay")
    return InitiativeOutcome(_KIND[trigger.kind], _strategy(trigger), (trigger.kind,))


@dataclass(frozen=True)
class ProactiveIntent:
    intent_id: str
    kind: Kind
    strategy: str
    person_id: str | None
    track_id: int | None


class InitiativeManager:
    """バスのイベントをきっかけに ``decide`` を呼び、声をかけると決めたら ``on_intent`` に渡す。

    きっかけは **イベントだけ**（入室・退出・顔の更新）。顔の更新はカメラのフレームごとに届くので、
    「何秒見つめ続けたか」はそのたびに確かめられる。時間を測るための仕組み（タイマー）は持たない。
    ``on_intent`` は、サーバーへ ``proactive.request`` を送る側（会話の接続 #35）が受け取る。
    """

    def __init__(
        self,
        world: World,
        bus: EventBus,
        *,
        person_info: Callable[[str | None], PersonInfo | None] = lambda _pid: None,
        peer_conversation: Callable[[], bool] = lambda: False,
        on_intent: Callable[[ProactiveIntent], None] | None = None,
        settings: ProactiveSettings | None = None,
    ) -> None:
        self._world = world
        self._bus = bus
        self._person_info = person_info
        self._peer = peer_conversation
        self._on_intent = on_intent
        self._settings = settings
        self._seq = itertools.count(1)
        self._tracks: dict[int, TrackState] = {}
        self._pending_since: float | None = None
        """自分が依頼を出して、応答がまだ始まっていない印。World に畳み込まれる前に次の依頼を出さないため。"""
        self._engaged: dict[int, float | None] = {}
        """追跡 ID → 声をかけた見つめの見始めの時刻（同じ見つめで繰り返さない）。"""
        self._last: dict[str | None, float] = {}
        """自分が最後に出した依頼。World に ProactiveDecided が畳み込まれる前の連続を防ぐ。"""

    def attach(self) -> None:
        self._bus.subscribe(Event, self.on_event, name="initiative")

    def on_event(self, event: Event) -> None:
        snap = self._world.snapshot()
        if isinstance(event, SentenceReceived) or (
            isinstance(event, TurnEnded) and not event.cancelled
        ):
            self._pending_since = None
        for t in snap.tracks:
            self._tracks[t.track_id] = t
        if isinstance(event, PersonEntered):
            self._fire(snap, "enter", event.track_id, event.person_id)
        elif isinstance(event, (FaceTracked, EyeContactChanged)):
            t = snap.track(event.track_id)
            if t is not None and not t.eye_contact:
                self._engaged.pop(
                    event.track_id, None
                )  # 目をそらした。次に見たら、また新しい見つめ
            if t is not None and t.status == "present" and t.eye_contact:
                self._fire(snap, "gaze", event.track_id, t.person_id)
        elif isinstance(event, PersonLeft):
            self._fire(snap, "leave", event.track_id, event.person_id)
            self._tracks.pop(event.track_id, None)
            self._engaged.pop(event.track_id, None)

    def _fire(
        self, snap: WorldState, kind: TriggerKind, track_id: int, person_id: str | None
    ) -> InitiativeOutcome:
        track = snap.track(track_id) or self._tracks.get(track_id)
        pid = person_id or (track.person_id if track else None)
        if self._last:
            by_person = dict(snap.conversation.proactive_at)
            for p, ts in self._last.items():
                if p is not None and ts > by_person.get(p, float("-inf")):
                    by_person[p] = ts
            newest_p, newest_ts = max(self._last.items(), key=lambda kv: kv[1])
            conv = snap.conversation
            if conv.last_proactive is None or newest_ts > conv.last_proactive:
                conv = replace(conv, last_proactive=newest_ts, last_proactive_person_id=newest_p)
            snap = replace(snap, conversation=replace(conv, proactive_at=tuple(by_person.items())))
        if self._pending_since is not None:
            conv = snap.conversation
            waiting = conv.awaiting_response_since
            if waiting is None or self._pending_since > waiting:
                snap = replace(
                    snap, conversation=replace(conv, awaiting_response_since=self._pending_since)
                )
        engaged = (
            kind == "gaze"
            and track is not None
            and track_id in self._engaged
            and self._engaged[track_id] == track.eye_contact_since
        )
        trigger = Trigger(kind, track, self._person_info(pid), self._peer(), engaged)
        out = decide(snap, trigger, settings=self._settings)
        if out.kind is not None and out.strategy is not None:
            intent = ProactiveIntent(
                intent_id=f"p{next(self._seq)}",
                kind=out.kind,
                strategy=out.strategy,
                person_id=pid,
                track_id=track_id,
            )
            self._last[pid] = snap.ts
            self._pending_since = snap.ts
            if kind == "gaze" and track is not None:
                self._engaged[track_id] = track.eye_contact_since
            self._bus.publish(ProactiveDecided(intent=out.kind, person_id=pid, reasons=out.reasons))
            if self._on_intent is not None:
                self._on_intent(intent)
        return out


__all__ = [
    "InitiativeManager",
    "InitiativeOutcome",
    "PersonInfo",
    "ProactiveIntent",
    "Trigger",
    "decide",
]

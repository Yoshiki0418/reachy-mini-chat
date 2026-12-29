"""FloorManager: 宛先判定（設計書 §3.3）。「いまの発話は、ロボットに向けられたものか」。

判断はルールと点数だけで決める（LLM は使わない）。**迷ったら黙る**: 割り込まれる不快さは、無視される
不快さより大きい。曖昧なときはうなずき（BACKCHANNEL）で「聞いているよ」と示す。

- 名前を呼ばれたら、それだけで応答する。
- そうでなければ、特徴の点数を足す。しきい値以上で応答、中間でうなずき、それ未満は無視。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

from ..core import Event, EventBus
from ..core.events import FloorDecided, SpeechEnded, TranscriptReceived
from ..core.settings import FloorSettings, GateSettings
from ..world import World, WorldState
from .types import Decider, Decision, FloorOutcome, Utterance

_FILLERS = re.compile(r"^(?:え[ーっ]*と?|あのー*|うー+ん?|あー+|んー+|ん+|ふむ|はは|あは)+$")
_ADDRESSING = (
    "こんにちは", "こんばんは", "おはよう", "ありがとう", "すみません", "ねえ", "ちょっと",
    "あなた", "きみ", "君", "ロボット", "教えて", "おしえて", "お願い", "おねがい",
)  # fmt: skip
_PUNCT = re.compile(r"[\s。、，．,.!！?？・~〜…「」『』()（）]+")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _content(text: str) -> str:
    return _PUNCT.sub("", _norm(text))


def decide(
    world: WorldState,
    utt: Utterance,
    *,
    floor: FloorSettings | None = None,
    gate: GateSettings | None = None,
) -> FloorOutcome:
    f = floor or FloorSettings()  # pyright: ignore[reportCallIssue]
    g = gate or GateSettings()  # pyright: ignore[reportCallIssue]
    text = _norm(utt.text)
    body = _content(utt.text)
    reasons: list[str] = []

    if any(n in text for n in f.name_list()):
        return FloorOutcome("respond", ("name_called",))
    if not body or _FILLERS.match(body):
        return FloorOutcome("ignore", ("no_content",))

    now = world.ts
    score = 0.0

    def add(points: float, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(reason)

    # 視線: 発話中の割合 / いま見ているか / 話者が見ているか
    if utt.eye_contact_ratio >= f.eye_ratio_strong:
        add(3.0, "eye_contact")
    elif utt.eye_contact_ratio >= f.eye_ratio_weak:
        add(1.5, "partial_eye_contact")
    gazing = world.gazing(now, min_s=g.eye_s)
    if utt.speaker_track_id is not None:
        speaker = world.track(utt.speaker_track_id)
        if speaker is None:
            reasons.append(
                "speaker_gone"
            )  # 話者が去った。ほかの人の視線を、その発話の宛先の根拠にしない
        elif speaker in gazing:
            add(2.0, "speaker_gazing")
        elif gazing:
            reasons.append("other_gazing")  # 見ているのは話者ではない人（点は足さない）
    elif gazing:
        add(2.0, "gazing")

    # 会話の継続
    conv = world.conversation
    asked = conv.last_robot_question
    if asked is not None:
        # 質問は文が届いた時刻に記録される。返事を待つのは、その質問を話し終えてから
        spoke_end = world.robot.last_spoke_end
        if spoke_end is not None and 0 <= spoke_end - asked <= f.playback_max_s:
            asked = spoke_end
    if asked is not None and now - asked <= f.follow_up_s:
        add(3.0, "follow_up_question")
    else:
        # 「ロボットの話が終わった」のは、サーバーの応答が終わった時刻ではなく、再生が終わった時刻
        ended = [t for t in (world.robot.last_spoke_end, conv.last_turn_ended) if t is not None]
        if ended and now - max(ended) <= f.recent_turn_s:
            add(1.5, "recent_turn")

    # 人数（事前確率）
    n = world.people_count
    if n == 1:
        add(1.0, "one_person")
    elif n >= 3:
        add(-1.0, "crowd")
    elif n == 0:
        add(-1.0, "no_face")

    if utt.peer_conversation:
        add(-3.0, "peer_conversation")
    if any(w in text for w in _ADDRESSING):
        add(1.0, "addressing_words")
    if world.robot.speaking:
        add(-1.0, "robot_speaking")

    decision: Decision
    if score >= f.respond_at:
        decision = "respond"
    elif score >= f.backchannel_at:
        decision = "backchannel"
    else:
        decision = "ignore"
    return FloorOutcome(decision, tuple(reasons))


def make_decider(floor: FloorSettings | None = None, gate: GateSettings | None = None) -> Decider:
    return lambda world, utt: decide(world, utt, floor=floor, gate=gate)


class FloorManager:
    """``TranscriptReceived`` を受けて判定し、``FloorDecided`` をバスに出す。

    ``on_decision`` は、サーバーへ ``floor.decision`` を送る側（会話の接続 #35）が受け取る。
    """

    def __init__(
        self,
        world: World,
        bus: EventBus,
        *,
        gaze_ratio: Callable[[str], float | None] = lambda _utt_id: None,
        on_decision: Callable[[str, FloorOutcome], None] | None = None,
        floor: FloorSettings | None = None,
        gate: GateSettings | None = None,
    ) -> None:
        self._world = world
        self._bus = bus
        self._gaze_ratio = gaze_ratio
        self._on_decision = on_decision
        self._floor = floor
        self._gate = gate
        self._durations: dict[str, float] = {}

    def attach(self) -> None:
        self._bus.subscribe(Event, self.on_event, name="floor-manager")

    def on_event(self, event: Event) -> None:
        if isinstance(event, SpeechEnded):
            self._durations[event.utt_id] = event.duration_s
            while len(self._durations) > 32:
                del self._durations[next(iter(self._durations))]
        elif isinstance(event, TranscriptReceived):
            self.handle_transcript(event)

    def handle_transcript(self, event: TranscriptReceived) -> FloorOutcome:
        utt = Utterance(
            text=event.text,
            duration_s=self._durations.pop(event.utt_id, 0.0),
            eye_contact_ratio=self._gaze_ratio(event.utt_id) or 0.0,
            doa_deg=self._world.snapshot().conversation.doa_deg,
        )
        outcome = decide(self._world.snapshot(), utt, floor=self._floor, gate=self._gate)
        self._bus.publish(
            FloorDecided(utt_id=event.utt_id, decision=outcome.decision, reasons=outcome.reasons)
        )
        if self._on_decision is not None:
            self._on_decision(event.utt_id, outcome)
        return outcome


__all__ = ["FloorManager", "decide", "make_decider"]

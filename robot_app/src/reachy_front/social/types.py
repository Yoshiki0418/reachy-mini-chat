"""宛先判定（FloorManager）の入出力。判断は ``(WorldState, Utterance) → FloorOutcome`` の純粋関数にする。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ..world import WorldState

Decision = Literal["respond", "backchannel", "ignore"]


@dataclass(frozen=True)
class Utterance:
    """話し終えた 1 発話について、ロボットが持っている材料。"""

    text: str
    duration_s: float = 2.0
    eye_contact_ratio: float = 0.0
    """発話区間のうち、正面（ロボット）を向いていた割合。"""
    doa_deg: float | None = None
    speaker_track_id: int | None = None
    """DoA の方向にいる人の追跡 ID（わかれば）。"""
    peer_conversation: bool = False
    """人同士が話している様子（複数の顔が互いを向いている・交互に話している）。"""


@dataclass(frozen=True)
class FloorOutcome:
    decision: Decision
    reasons: tuple[str, ...] = ()


Decider = Callable[[WorldState, Utterance], FloorOutcome]

__all__ = ["Decider", "Decision", "FloorOutcome", "Utterance"]

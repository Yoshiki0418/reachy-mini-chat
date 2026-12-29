"""サーバーへ毎ターン添付する context の組み立て（設計書 §3.5 / §2 の context）。

人物の記憶はロボットが持つので、ここで名前・親密度・事実・要約をまとめて渡す。
親密度は来訪履歴から出す（#49）。同定できない相手には person を付けない。
"""

from __future__ import annotations

from datetime import datetime, tzinfo

from reachy_protocol.messages import PersonProfile, Situation, TurnContext

from .familiarity import FamiliaritySettings, classify
from .store import MemoryStore

MAX_FACTS = 5


def build_context(
    store: MemoryStore,
    person_id: str | None,
    *,
    now: float,
    people_count: int,
    others_present: list[str] | None = None,
    tz: tzinfo | None = None,
    max_facts: int = MAX_FACTS,
    familiarity: FamiliaritySettings | None = None,
) -> TurnContext:
    """person_id が None か、記憶にいない人なら person=None（名前を呼び間違えない）。"""
    local = (
        datetime.fromtimestamp(now, tz).astimezone(tz)
        if tz
        else datetime.fromtimestamp(now).astimezone()
    )
    day_start = local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    today = store.visits_since(day_start)
    situation = Situation(
        people_count=max(0, people_count),
        local_time=local,
        others_present=[n[:32] for n in (others_present or []) if n][:20],
        first_visitor_today=not today,
    )
    if person_id is None or not store.has_person(person_id):
        return TurnContext(person=None, situation=situation)

    visits = store.visits(person_id)
    current = visits[-1] if visits and visits[-1].left_at is None else None
    prior = [v.entered_at for v in visits if current is None or v.id != current.id]
    fam = classify(prior, now, settings=familiarity or FamiliaritySettings(), tz=tz)
    first_today = (today[0].id == current.id) if current and today else not today
    situation = situation.model_copy(update={"first_visitor_today": first_today})
    name = store.name(person_id)
    facts = store.recent_facts(person_id, max_facts)
    store.touch_facts(person_id, facts, now=now)  # 使った事実は新しいまま残す
    profile = PersonProfile(
        id=person_id,
        name=name[:32] if name else None,
        familiarity=fam.category,
        visit_count=fam.visits_total,
        streak_days=fam.streak_days,
        days_absent=fam.days_absent,
        facts=[f[:200] for f in facts],
        last_summary=(store.last_summary(person_id) or "")[:1000] or None,
    )
    return TurnContext(person=profile, situation=situation)

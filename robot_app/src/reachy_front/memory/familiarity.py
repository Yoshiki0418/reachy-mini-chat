"""親密度の区分（設計書 §3.5）。来訪履歴から決める純粋関数。

呼び出し側は「いま始まった来訪より前の来訪」の入室時刻を渡す。回数は今回の来訪を含めて数える
（「来訪 2〜4 回」の 2 回目は、前の来訪が 1 件あるとき）。日付はタイムゾーンの暦日で区切る。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo
from typing import Literal

Familiarity = Literal["first_time", "new", "daily", "regular", "long_absence", "returning_today"]


@dataclass(frozen=True)
class FamiliaritySettings:
    daily_window_days: int = 7
    daily_min_days: int = 5
    regular_window_days: int = 30
    regular_min_visits: int = 4
    long_absence_days: int = 14


@dataclass(frozen=True)
class FamiliarityResult:
    category: Familiarity
    streak_days: int  # 今日を含む連続来訪日数
    days_absent: int | None  # 前回の来訪から今日までの暦日数。初回は None
    visits_total: int  # 今回を含む


def _day(ts: float, tz: tzinfo | None) -> date:
    return datetime.fromtimestamp(ts, tz).date()


def classify(
    prior_entered_at: Iterable[float],
    now: float,
    *,
    settings: FamiliaritySettings = FamiliaritySettings(),
    tz: tzinfo | None = None,
) -> FamiliarityResult:
    """区分の優先順: first_time → returning_today → long_absence → daily → regular → new。

    どれにも当たらない人（来訪が 5 回以上あるが直近は少ない等）は new と同じ扱いにする。
    """
    today = _day(now, tz)
    prior = [t for t in prior_entered_at if t <= now]
    if not prior:
        return FamiliarityResult("first_time", 1, None, 1)

    days = {_day(t, tz) for t in prior} | {today}
    streak = 0
    d = today
    while d in days:
        streak += 1
        d -= timedelta(days=1)

    days_absent = (today - _day(max(prior), tz)).days
    total = len(prior) + 1

    def in_window(n: int) -> list[date]:
        return [x for x in days if 0 <= (today - x).days < n]

    recent_visits = (
        sum(1 for t in prior if (today - _day(t, tz)).days < settings.regular_window_days) + 1
    )

    if days_absent == 0:
        category: Familiarity = "returning_today"
    elif days_absent >= settings.long_absence_days:
        category = "long_absence"
    elif len(in_window(settings.daily_window_days)) >= settings.daily_min_days:
        category = "daily"
    elif recent_visits >= settings.regular_min_visits:
        category = "regular"
    else:
        category = "new"
    return FamiliarityResult(category, streak, days_absent, total)

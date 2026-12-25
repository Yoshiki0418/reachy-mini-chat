from datetime import datetime, timedelta, timezone

from reachy_front.core.settings import MemorySettings
from reachy_front.memory.familiarity import FamiliaritySettings, classify

TZ = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 25, 10, 0, tzinfo=TZ)


def ts(days_ago: int, hour: int = 9) -> float:
    d = (NOW - timedelta(days=days_ago)).replace(hour=hour, minute=0)
    return d.timestamp()


def run(prior, **kw):
    return classify(prior, NOW.timestamp(), tz=TZ, **kw)


def test_first_time_without_history():
    r = run([])
    assert (r.category, r.streak_days, r.days_absent, r.visits_total) == ("first_time", 1, None, 1)


def test_new_with_few_visits():
    r = run([ts(3)])
    assert (r.category, r.days_absent, r.visits_total) == ("new", 3, 2)


def test_regular_needs_four_visits_in_30_days_including_current():
    assert run([ts(20), ts(10)]).category == "new"  # 計 3 回
    assert run([ts(20), ts(10), ts(5)]).category == "regular"  # 計 4 回
    assert run([ts(31), ts(10), ts(5)]).category == "new"  # 31 日前は窓の外


def test_daily_needs_five_days_in_last_seven_including_today():
    assert run([ts(1), ts(2), ts(3)]).category == "regular"  # 今日を入れて 4 日
    r = run([ts(1), ts(2), ts(3), ts(4)])  # 5 日
    assert r.category == "daily" and r.streak_days == 5
    assert run([ts(1), ts(2), ts(3), ts(7)]).category == "regular"  # 7 日前は窓の外（6 日前まで）
    assert run([ts(1), ts(2), ts(4), ts(6)]).category == "daily"  # 連続でなくても 5 日


def test_streak_breaks_on_gap():
    r = run([ts(1), ts(2), ts(4), ts(5)])
    assert r.streak_days == 3


def test_long_absence_boundary():
    assert run([ts(14)]).category == "long_absence"
    assert run([ts(13)]).category == "new"
    r = run([ts(60), ts(61)])
    assert r.category == "long_absence" and r.days_absent == 60 and r.streak_days == 1


def test_returning_today_wins():
    r = run([ts(0, hour=8)])
    assert r.category == "returning_today" and r.days_absent == 0
    assert run([ts(0, hour=8), ts(1), ts(2), ts(3), ts(4)]).category == "returning_today"


def test_day_boundary_uses_local_calendar_day():
    late = datetime(2026, 12, 24, 23, 59, tzinfo=TZ).timestamp()
    just_after = datetime(2026, 12, 25, 0, 1, tzinfo=TZ)
    r = classify([late], just_after.timestamp(), tz=TZ)
    assert r.category == "new" and r.days_absent == 1


def test_future_timestamps_ignored():
    assert run([NOW.timestamp() + 100]).category == "first_time"


def test_thresholds_from_settings(monkeypatch):
    prior = [ts(1), ts(2), ts(3)]
    assert run(prior).category == "regular"
    s = FamiliaritySettings(daily_min_days=4)
    assert run(prior, settings=s).category == "daily"
    monkeypatch.setenv("FAM_LONG_ABSENCE_DAYS", "3")
    s2 = MemorySettings().familiarity()  # pyright: ignore[reportCallIssue]
    assert run([ts(3)], settings=s2).category == "long_absence"


def test_defaults_match_design():
    assert MemorySettings().familiarity()  # pyright: ignore[reportCallIssue] == FamiliaritySettings(7, 5, 30, 4, 14)

"""親密度別の話しかけ方（#65）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from reachy_protocol.messages import PersonProfile, Situation, TurnContext
from reachy_server.agent.prompt import render_context
from reachy_server.agent.strategy import render_strategy
from reachy_server.responder import TurnRequest

JST = timezone(timedelta(hours=9))


def situation(hour: int = 9, weekday_offset: int = 3, first: bool = False) -> Situation:
    # 2026-12-24 は木曜日。weekday_offset で月曜(−3)・金曜(+1) などにずらす
    t = datetime(2026, 12, 24, hour, 30, tzinfo=JST) + timedelta(days=weekday_offset - 3)
    return Situation(people_count=1, local_time=t, first_visitor_today=first)


def person(**kw) -> PersonProfile:
    base = dict(id="p1", name="山田", familiarity="regular", visit_count=10)
    return PersonProfile(**{**base, **kw})  # type: ignore[arg-type]


def text_of(strategy: str, sit: Situation, p: PersonProfile | None) -> str:
    out = render_strategy(strategy, sit, p)
    assert out is not None, strategy
    return out


FAMILIARITY_STRATEGIES = [
    "first_time", "unknown", "new", "daily", "regular", "long_absence", "returning_short",
]  # fmt: skip

SCOLDING = ("最近来てない", "来てなかった", "どうして来", "なんで来", "サボ", "ノルマ", "もっと来")


@pytest.mark.parametrize("v", FAMILIARITY_STRATEGIES)
def test_every_greeting_strategy_is_rendered_and_never_scolds(v):
    text = text_of(f"greet:{v}", situation(), person())
    assert len(text) > 20
    assert not any(w in text for w in SCOLDING)


def test_each_familiarity_has_its_own_instruction():
    texts = {v: text_of(f"greet:{v}", situation(), person()) for v in FAMILIARITY_STRATEGIES}
    assert "自己紹介" in texts["first_time"] and "名前を尋ねる" in texts["first_time"]
    assert "名前で呼" in texts["new"] and "前回" in texts["new"]
    assert "連続日数" in texts["daily"]
    assert "覚えていること" in texts["regular"]
    assert "久しぶり" in texts["long_absence"] and "責めたり" in texts["long_absence"]
    assert "おかえり" in texts["returning_short"]
    assert "名前を尋ねる" in texts["unknown"]


def test_long_absence_and_streak_details_come_from_the_profile():
    text = text_of(
        "greet:long_absence", situation(), person(familiarity="long_absence", days_absent=30)
    )
    assert "前回から 30 日ぶり" in text
    assert "5 日連続" in text_of("greet:daily", situation(), person(streak_days=5))
    one = text_of("greet:daily", situation(), person(streak_days=1))
    assert "日連続" not in one.replace("連続日数", "")
    short = text_of("greet:regular", situation(), person(days_absent=3))
    assert "日ぶり" not in short  # 14 日未満は「ぶり」と言わない


@pytest.mark.parametrize(
    ("hour", "word"), [(7, "おはよう"), (12, "こんにちは"), (15, "こんにちは"), (20, "こんばんは")]
)
def test_greeting_word_follows_the_time_of_day(hour, word):
    assert f"「{word}」" in text_of("greet:regular", situation(hour), person())


def test_late_night_is_caring_not_scolding():
    text = text_of("greet:regular", situation(1), person())
    assert "深夜" in text and "責めない" in text


def test_weekday_and_first_visitor_hints():
    assert "週の始まり" in (
        render_strategy("greet:regular", situation(weekday_offset=0), person()) or ""
    )
    assert "週末前" in (
        render_strategy("greet:regular", situation(weekday_offset=4), person()) or ""
    )
    assert "週の始まり" not in (render_strategy("greet:regular", situation(), person()) or "")
    assert "いちばん最初" in (
        render_strategy("greet:regular", situation(first=True), person()) or ""
    )


def test_unidentified_person_still_works():
    assert "名前を尋ねる" in text_of("greet:unknown", situation(), None)


def test_engage_and_see_off():
    assert "じっと見ている" in text_of("engage:regular", situation(), person())
    assert "じっと見ている" in text_of("engage:unknown", situation(), None)
    off = text_of("see_off:short", situation(), person())
    assert "見送る" in off and "挨拶" not in off  # 見送りに時間帯の挨拶は付けない


@pytest.mark.parametrize("s", ["daily_streak", "greet:", "greet:vip", "x", "see_off:", ""])
def test_unknown_strategy_is_not_rendered(s):
    assert render_strategy(s, situation(), person()) is None


def test_render_context_uses_the_rendered_text_and_falls_back_to_the_raw_code():
    ctx = TurnContext(person=person(), situation=situation())
    ok = render_context(
        TurnRequest(ref="i", context=ctx, proactive_kind="greet", strategy="greet:regular")
    )
    assert "話しかけ方の方針: よく来てくれる人" in ok and "greet:regular" not in ok
    raw = render_context(
        TurnRequest(ref="i", context=ctx, proactive_kind="greet", strategy="mystery")
    )
    assert "話しかけ方の方針: mystery" in raw

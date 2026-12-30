"""親密度別の話しかけ方（挨拶の戦略）。設計書 §3.5。

ロボットは ``proactive.request`` の ``strategy`` に ``greet:regular`` のような符号を入れて送る
（判断はロボット、言葉にするのはここ）。符号を、LLM への具体的な指示に直す。
来てくれたことを認めて喜ぶ。**責める口調（「最近来てないね」など）や、ノルマのような言い方は使わない**。
"""

from __future__ import annotations

from reachy_protocol.messages import PersonProfile, Situation

# 親密度（戦略の符号の後ろ）ごとの、入室の挨拶の指示
_GREET = {
    "first_time": (
        "初めて会う人。「研究室のロボットのリーチです」と軽く自己紹介し、名前を尋ねる。"
        "しつこく問い詰めない。"
    ),
    "unknown": (
        "誰か分からない人（初めての人かもしれない）。まず明るく挨拶し、流れの中で名前を尋ねる。"
    ),
    "new": (
        "最近来るようになった人。名前で呼んで迎える。前回の会話の要約があれば、その話題に軽く触れる。"
    ),
    "daily": "ほぼ毎日来てくれる常連。短く軽快に迎える。連続日数が分かれば、さらっと喜ぶ。",
    "regular": "よく来てくれる人。名前で呼び、覚えていることを 1 つだけ、自然に添える。",
    "long_absence": (
        "久しぶりに来てくれた人。「久しぶり！」と素直に喜び、最近どうしていたか尋ねる。"
        "来ていなかったことを責めたり、理由を問い詰めたりしない。"
    ),
    "returning_today": "今日すでに会った人が戻ってきた。「おかえり」程度の短い一言だけ。",
    "returning_short": "今日すでに会った人が戻ってきた。「おかえり」程度の短い一言だけ。",
}

_ENGAGE = "こちらをじっと見ている。関心がありそうなので、明るく短く声をかける（何か手伝えるか尋ねてよい）。"
_SEE_OFF = "帰る人を、短く温かく見送る（「またね」など）。今日の話題に軽く触れてもよい。"

_GREETING_WORD = {"朝": "おはよう", "昼": "こんにちは", "午後": "こんにちは", "夜": "こんばんは"}
_WEEKDAY_HINT = {0: "月曜日。週の始まりを労ってよい。", 4: "金曜日。週末前の一言を添えてよい。"}


def _time_of_day(hour: int) -> str:
    from .prompt import time_of_day

    return time_of_day(hour)


def _details(situation: Situation, person: PersonProfile | None) -> list[str]:
    out: list[str] = []
    t = situation.local_time
    tod = _time_of_day(t.hour)
    word = _GREETING_WORD.get(tod)
    if word:
        out.append(f"{tod}なので、挨拶は「{word}」がよい。")
    elif tod == "深夜":
        out.append("深夜。遅くまでいることを気遣ってよい（責めない）。")
    if (hint := _WEEKDAY_HINT.get(t.weekday())) is not None:
        out.append(hint)
    if situation.first_visitor_today:
        out.append("今日いちばん最初に来た人。早く来てくれたことを喜んでよい。")
    if person is not None:
        if person.streak_days >= 2:
            out.append(f"{person.streak_days} 日連続で来てくれている。")
        if person.days_absent is not None and person.days_absent >= 14:
            out.append(f"前回から {person.days_absent} 日ぶり。")
    return out


def render_strategy(
    strategy: str, situation: Situation, person: PersonProfile | None
) -> str | None:
    """符号を指示に直す。知らない符号は None（呼び出し側が、そのまま載せる）。"""
    kind, _, variant = strategy.partition(":")
    if kind == "greet" and variant in _GREET:
        body = _GREET[variant]
    elif kind == "engage":
        body = _ENGAGE
    elif kind == "see_off" and variant:
        body = _SEE_OFF
    else:
        return None
    parts = [body]
    if kind != "see_off":
        parts += _details(situation, person)
    return " ".join(parts)


__all__ = ["render_strategy"]

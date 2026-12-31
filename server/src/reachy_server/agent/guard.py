"""応答のガード（設計書 §4.2）。LLM の出した文を、TTS に渡す前に検査・整形する。

- 文数・文字数の上限（音声は短く: 1〜3 文）。超えた分は読み上げない。
- 禁止事項: 容姿の評価、機微情報の詮索、責める口調・ノルマの言い方。当たった文は読み上げない
  （文ごとに判断するので、ストリーミングのまま使える）。
- 読み上げの正規化: 記号（%・℃・km/h など）を読みに直し、Markdown の記号・URL・絵文字を除く。

判断はルールだけ（LLM は使わない）。違反の記録には**種類だけ**を残し、本文は残さない（個人情報）。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

FALLBACK = "えっと、もう一度言ってくれる？"

# 容姿の評価（褒めても貶しても、容姿には触れない）
_APPEARANCE = (
    "かわいい", "可愛い", "きれい", "綺麗", "美人", "イケメン", "ブス", "不細工", "ぶさいく",
    "太って", "太った", "痩せて", "やせて", "ぽっちゃり", "ハゲ", "禿げ", "老けて", "若く見え",
    "スタイルがいい", "スタイルいい", "足が長", "顔が小さ", "ブサイク", "デブ",
)  # fmt: skip
# 機微情報の詮索（質問の形で、聞き出そうとするもの）
_PRYING_WORDS = (
    r"(年収|給料|貯金|借金|住所|電話番号|本籍|宗教|信仰|支持政党|政党|病気|病名|持病|通院|"
    r"彼氏|彼女|恋人|結婚|年齢|何歳|いくつ|体重|身長|国籍|出身国|血液型|学歴)"
)
_PRYING = re.compile(
    _PRYING_WORDS
    + r".{0,12}(は|って|を|が)?.{0,6}(いくら|どこ|何|なに|教えて|聞かせて|いる|ある|ですか|ますか|の？|の\?|かな|かい)"
    + r"|"
    + _PRYING_WORDS
    + r"(は|って|を|が)?[？?]"  # 「何歳？」「住所は？」のような、短い問い
)
# 責める口調・ノルマ
_SCOLDING = (
    "最近来てない", "最近来なかった", "来てなかった", "なんで来な", "どうして来な", "サボ", "ノルマ",
    "もっと来", "来なきゃ", "来ないと", "ちゃんと来", "来るべき", "怠け", "さぼ",
)  # fmt: skip

_REPLACEMENTS = (
    (re.compile(r"km/h", re.I), "キロ毎時"),
    (re.compile(r"m/s", re.I), "メートル毎秒"),
    (re.compile(r"(\d)\s*°\s*C", re.I), r"\1度"),
    (re.compile(r"(\d)\s*℃"), r"\1度"),
    (re.compile(r"°"), "度"),
    (re.compile(r"(\d)\s*(?:%|％)"), r"\1パーセント"),
    (re.compile(r"(?:%|％)"), "パーセント"),
    (re.compile(r"(\d)\s*kg", re.I), r"\1キロ"),
    (re.compile(r"(\d)\s*km", re.I), r"\1キロ"),
    (re.compile(r"(\d)\s*cm", re.I), r"\1センチ"),
    (re.compile(r"(\d)\s*mm", re.I), r"\1ミリ"),
    (re.compile(r"[¥￥]\s*(\d[\d,]*)"), r"\1円"),
    (re.compile(r"&"), "と"),
    (re.compile(r"→|⇒"), "から"),
    (re.compile(r"[~〜～]"), "から"),
    (re.compile(r"[※★☆♪♬♡♥◆◇■□●○▲△▼▽]"), ""),
    (re.compile(r"…+|\.{3,}"), "、"),
)
# 文の分割（text.py）と同じ範囲: ASCII の URL 文字だけ。続く日本語は消さない
_URL = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*", re.I)
_MARKDOWN = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*・]\s+|^\s*\d+[.)]\s+)", re.M)
_EMOJI = re.compile("[\U0001f300-\U0001faff\U00002600-\U000027bf\U0001f000-\U0001f2ff\ufe0f\u200d]")


def normalize_for_speech(text: str) -> str:
    t = text  # 全角の「％」「℃」なども、下の規則で直す
    t = _URL.sub("", t)
    t = _MARKDOWN.sub("", t)
    t = _EMOJI.sub("", t)
    for pattern, repl in _REPLACEMENTS:
        t = pattern.sub(repl, t)
    return re.sub(r"[ \t　]+", " ", t).strip()


def violations(text: str) -> list[str]:
    """違反の種類（``appearance`` / ``prying`` / ``scolding``）。なければ空。"""
    out: list[str] = []
    n = unicodedata.normalize("NFKC", text)
    if any(w in n for w in _APPEARANCE):
        out.append("appearance")
    if _PRYING.search(n):
        out.append("prying")
    if any(w in n for w in _SCOLDING):
        out.append("scolding")
    return out


def _truncate(text: str, limit: int) -> str:
    """``limit`` 文字までに切る。読点（、）があれば、その手前で切って「。」を付ける。"""
    cut = text[:limit]
    k = cut.rfind("、")
    return (cut[:k] if k > 0 else cut).rstrip("、 ") + "。"


@dataclass
class ReplyGuard:
    """1 ターン分の応答を、文ごとに見ていく。``feed`` が文字列を返せば、それを読み上げる。"""

    max_sentences: int = 3
    max_chars: int = 240
    sentences: int = 0
    chars: int = 0
    seen: int = 0
    blocked: list[str] = field(default_factory=list[str])
    """止めた文の違反の種類（本文は持たない）。"""

    def feed(self, sentence: str) -> str | None:
        self.seen += 1
        text = normalize_for_speech(sentence)
        if not text or not re.search(r"[\w぀-ヿ一-鿿]", text):
            return None  # 読み上げるものがない（記号だけ）
        if (kinds := violations(text)) != []:
            self.blocked.extend(kinds)
            return None
        if self.sentences >= self.max_sentences:
            return None  # 多すぎる分は読み上げない
        if self.chars + len(text) > self.max_chars:
            if self.sentences > 0:
                return None  # 長すぎる分は読み上げない
            text = _truncate(text, self.max_chars)  # 最初の 1 文が長すぎても、無言にはしない
        self.sentences += 1
        self.chars += len(text)
        return text

    def finish(self) -> str | None:
        """何か言うはずだったのに、すべて止まったときの代わりの一言（無言で終わらない）。"""
        if self.blocked and self.sentences == 0:
            return FALLBACK
        return None


__all__ = ["FALLBACK", "ReplyGuard", "normalize_for_speech", "violations"]

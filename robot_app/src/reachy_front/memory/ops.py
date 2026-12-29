"""サーバーの LLM が出した記憶操作（memory.op）の検証と適用（設計書 §2.4）。

人物の記憶の正はロボット側にある。LLM の出力は信用せず、名前らしさ・長さ・重複・機微情報を検査して
から保存し、結果を ``memory.ack`` で返す。却下の理由は短い英語の符号（サーバーのログ用）。
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Callable
from datetime import datetime, tzinfo
from typing import Literal

from reachy_protocol.messages import MemoryAck, MemoryOp, Message

from ..client import ServerClient
from .store import MemoryStore

log = logging.getLogger(__name__)

NAME_MAX = 32  # protocol の PersonProfile.name の上限
FACT_MAX = 200  # protocol の PersonProfile.facts の 1 件の上限
EPISODE_MAX = 1000

# 名前ではないもの（「わからない」「なし」など、LLM が埋めがちな語）
_NOT_A_NAME = frozenset(
    {
        "不明",
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "なし",
        "無し",
        "ない",
        "わからない",
        "分からない",
        "未定",
        "名無し",
        "ななし",
        "名前",
        "なまえ",
        "あなた",
        "きみ",
        "君",
        "ユーザー",
        "user",
        "お客様",
        "さん",
        "くん",
        "ちゃん",
    }
)
# 名前に入らない記号（文や URL・メールを名前として覚えない）
_NAME_FORBIDDEN = re.compile(r"[。、，．！？!?:;：；@/\\<>{}\[\]()（）「」『』=*#$%^&|~`\"']")

# 機微情報（保存しない）。語は部分一致。
_SENSITIVE_WORDS = (
    "パスワード", "暗証", "マイナンバー", "個人番号", "クレジット", "カード番号", "口座", "password",
    "病気", "病名", "診断", "通院", "入院", "うつ病", "癌", "がん患者", "精神疾患",
    "宗教", "信仰", "信者", "創価", "統一教会", "支持政党", "政党", "投票",
    "性的指向", "同性愛", "ゲイ", "レズビアン", "犯罪歴", "逮捕", "前科",
    "年収", "給料", "借金", "住所", "電話番号", "本籍", "国籍", "被差別",
)  # fmt: skip
_SECRETS = (
    re.compile(r"\d[\d\- ()]{6,}\d"),  # 長い数字列（電話・カード・番号類。括弧つきの区切りも）
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),  # メールアドレス
    re.compile(r"https?://", re.I),
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

Reason = str


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def validate_name(value: str) -> tuple[str | None, Reason | None]:
    """(整えた名前, None) か (None, 却下理由)。"""
    name = _norm(value)
    if not name:
        return None, "empty"
    if _CONTROL.search(name) or "\n" in name or "\r" in name:
        return None, "bad_chars"
    if len(name) > NAME_MAX:
        return None, "too_long"
    if _NAME_FORBIDDEN.search(name):
        return None, "not_a_name"
    if name.lower() in _NOT_A_NAME or all(not ch.isalpha() for ch in name):
        return None, "not_a_name"
    if len(name.split()) > 3:  # 文を名前として渡された
        return None, "not_a_name"
    if _has_secret(name):
        return None, "sensitive"
    return name, None


_DATE = re.compile(  # 暦の日付（年 1900〜2099、月日が妥当で、前後に数字や区切りが続かない）は番号ではない
    r"(?<![\d\-/.])(?:19|20)\d{2}([-/.])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])(?![\d\-/.]*\d)"
)


def _has_secret(text: str) -> bool:
    text = unicodedata.normalize("NFKC", text)  # 全角の連絡先も同じに見る
    # メール・URL は日付を除く前に見る（2027-01-15@example.com のような名前を見逃さない）
    if _SECRETS[1].search(text) or _SECRETS[2].search(text):
        return True
    return bool(_SECRETS[0].search(_DATE.sub(" ", text)))


def validate_fact(value: str) -> tuple[str | None, Reason | None]:
    fact = _norm(value)
    if not fact:
        return None, "empty"
    if _CONTROL.search(fact):
        return None, "bad_chars"
    if len(fact) > FACT_MAX:
        return None, "too_long"
    low = fact.lower()
    if _has_secret(fact) or any(w in low for w in _SENSITIVE_WORDS):
        return None, "sensitive"
    return fact, None


def validate_episode(value: str) -> tuple[str | None, Reason | None]:
    """会話の要約。語の一覧では弾かず（誤検出が多い）、秘密らしい文字列だけ弾く。"""
    text = value.strip()
    if not text:
        return None, "empty"
    if _CONTROL.search(text.replace("\n", " ")):
        return None, "bad_chars"
    if len(text) > EPISODE_MAX:
        return None, "too_long"
    if _has_secret(text):
        return None, "sensitive"
    return text, None


class MemoryOpHandler:
    """memory.op を検証して ``MemoryStore`` に適用する。

    ``on_forgotten(person_id)`` は forget を適用したあとに呼ぶ（サーバーへの ``person.forget`` など、#54）。
    """

    def __init__(
        self,
        store: MemoryStore,
        *,
        wall_clock: Callable[[], float] = time.time,
        tz: tzinfo | None = None,
        on_forgotten: Callable[[str], None] | None = None,
    ) -> None:
        self._store = store
        self._wall = wall_clock
        self._tz = tz
        self._on_forgotten = on_forgotten

    def apply(self, op: MemoryOp) -> MemoryAck:
        result, reason = self._apply(op)
        if result == "rejected":
            log.info("memory.op を却下: %s %s", op.op, reason)  # 値は書かない（個人情報）
        return MemoryAck(op_id=op.op_id, result=result, reason=reason)

    def _apply(self, op: MemoryOp) -> tuple[Literal["applied", "rejected"], Reason | None]:
        s = self._store
        if not s.has_person(op.person_id):
            return "rejected", "unknown_person"
        if op.op == "forget":
            try:
                if self._on_forgotten is not None:
                    self._on_forgotten(op.person_id)  # 先に約束してから消す（落ちても送り直せる）
                s.forget_person(op.person_id)
            except OSError:
                log.exception("forget を適用できなかった")
                return "rejected", "storage_error"  # 約束を保存できなければ消さない
            return "applied", None
        if s.consent(op.person_id) == "refused":
            return "rejected", "consent_refused"
        value = op.value or ""
        if op.op == "set_name":
            name, reason = validate_name(value)
            if name is None:
                return "rejected", reason
            s.set_name(op.person_id, name)
        elif op.op == "add_fact":
            fact, reason = validate_fact(value)
            if fact is None:
                return "rejected", reason
            if not s.add_fact(op.person_id, fact, now=self._wall(), source=op.op_id):
                return "rejected", "duplicate"
        else:  # add_episode
            text, reason = validate_episode(value)
            if text is None:
                return "rejected", reason
            day = datetime.fromtimestamp(self._wall(), self._tz).date().isoformat()
            s.add_episode(op.person_id, day, text)
        return "applied", None


def attach(handler: MemoryOpHandler, link: ServerClient) -> None:
    """ServerClient に登録する。受けた memory.op を適用し、結果を memory.ack で返す。"""

    async def on_op(msg: Message) -> None:
        assert isinstance(msg, MemoryOp)
        ack = handler.apply(msg)
        await link.reply_memory_ack(ack.op_id, ack.result, ack.reason)

    link.on_message(MemoryOp, on_op)

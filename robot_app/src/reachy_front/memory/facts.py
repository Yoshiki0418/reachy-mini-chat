"""事実メモリの整理（重複・矛盾の統合。#53）。判断はすべて純粋関数。

- 同じ内容（表記ゆれ・語尾・句読点・全角半角の違い）は足さない。
- 新しい文が古い文を含んで詳しくなっているときは、古いほうを置き換える。古い文が新しい文を含むなら足さない。
- 値が 1 つしか取れない項目（好きな色・出身・所属など）で、値が変わったら、新しいほうで置き換える。
  何でも矛盾とは見ない（趣味などは両立するので、別々に残す）。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

# 値が 1 つだけの項目。「<項目>は<値>」の形のときだけ矛盾として扱う
SINGLE_VALUED = (
    "好きな色", "出身", "出身地", "所属", "学年", "専攻", "研究テーマ", "研究室", "誕生日",
    "血液型", "担当", "職業",
)  # fmt: skip
_KEY = re.compile(rf"^({'|'.join(SINGLE_VALUED)})(?:は|が|:)(.+)$")
_PUNCT = re.compile(r"[\s。、，．!！?？・~〜…「」『』()（）\"'`]+")
_STRAY_SEP = re.compile(r"[.,](?!\d)|(?<!\d)[.,]")  # 数字の間の小数点・桁区切りは残す
_ENDING = re.compile(
    r"(?:でした|ました|です|ます|だよ|だね)(?:よ|ね)?$"
)  # 値の末尾の仮名（あやね・あかね）を削らないよう、丁寧語の語尾だけを 1 回
_NEGATION = re.compile(r"ない|ません|なかった|なく|無い|ぬ$|ず$")
MIN_CONTAIN = 6  # 包含で同じ話題と見る最小の長さ（短い語での誤判定を避ける）


def normalize_fact(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = _STRAY_SEP.sub("", _PUNCT.sub("", t))
    return _ENDING.sub("", t) or t


@dataclass(frozen=True)
class Plan:
    skip: bool = False  # 足さない（すでに同じか、もっと詳しい文がある）
    replace_ids: list[int] = field(default_factory=list[int])  # 足す代わりに置き換える古い行


def plan_add(new: str, existing: Sequence[tuple[int, str]]) -> Plan:
    n = normalize_fact(new)
    nk = _KEY.match(n)
    replace: list[int] = []
    for fid, old in existing:
        o = normalize_fact(old)
        ok = _KEY.match(o)
        if nk and ok and nk.group(1) == ok.group(1):  # 同じ項目は、値だけで比べる（包含で見ない）
            if nk.group(2) == ok.group(2):
                return Plan(skip=True)
            replace.append(fid)
            continue
        negated = bool(_NEGATION.search(n)) != bool(_NEGATION.search(o))
        if o == n:
            return Plan(skip=True)
        contained = (len(n) >= MIN_CONTAIN and n in o) or (len(o) >= MIN_CONTAIN and o in n)
        if (
            contained and negated
        ):  # 肯定と否定の言い換え: 重複ではなく訂正なので、新しいほうで置き換える
            replace.append(fid)
        elif len(n) >= MIN_CONTAIN and n in o:
            return Plan(skip=True)
        elif len(o) >= MIN_CONTAIN and o in n:
            replace.append(fid)
    return Plan(replace_ids=replace)

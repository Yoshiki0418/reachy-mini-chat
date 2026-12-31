"""応答テキストの文分割。LLM のストリームを文単位で TTS に流すために使う。"""

from __future__ import annotations

import re

SENTENCE_END = "。.!?！？\n"
_URL_START = re.compile(r"https?://", re.I)
_URL_CHAR = re.compile(r"[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]")


def _url_end(buffer: str, i: int) -> int | None:
    """``i`` から URL が始まっていれば、その終わり（ASCII の URL 文字が続く間）。なければ None。"""
    if not _URL_START.match(buffer, i):
        return None
    j = i
    while j < len(buffer) and _URL_CHAR.match(buffer[j]):
        j += 1
    return j


def _dot_run(buffer: str, i: int) -> tuple[int, int]:
    """``i`` の「.」から始まる連続が「...」以上ならその終わり。短く終わるなら (0, 0)。

    チャンクの末尾で 2 つ以下なら、続きが来るかもしれないので (0, -1)。
    """
    j = i
    while j < len(buffer) and buffer[j] == ".":
        j += 1
    if j - i >= 3:
        return (i, j)
    if j >= len(buffer) and i > 0 and buffer[i - 1] != "." and j - i >= 2:
        return (0, -1)
    return (0, 0)


def _is_end(buffer: str, i: int) -> bool | None:
    """``buffer[i]`` が文の終わりか。まだ決められない（続きが要る）なら None。"""
    ch = buffer[i]
    if ch != ".":
        return True
    prev_digit = i > 0 and buffer[i - 1].isdigit()
    if i + 1 >= len(buffer):
        return None if prev_digit else True  # 数字のあとの「.」は、小数点かもしれない
    nxt = buffer[i + 1]
    if prev_digit and nxt.isdigit():
        return False
    # 「1. りんご」の番号は文の終わりではない
    return not (prev_digit and nxt in " \t　" and _is_list_marker(buffer, i))


def _is_list_marker(buffer: str, i: int) -> bool:
    """``buffer[i]`` の「.」が、行頭の 1〜2 桁の数字のあとか（番号付きリストの番号）。"""
    k = i
    while k > 0 and buffer[k - 1].isdigit():
        k -= 1
    return i - k <= 2 and (k == 0 or buffer[k - 1] == "\n")


def split_completed(buffer: str) -> tuple[list[str], str]:
    """buffer から区切り文字で終わる完結文を切り出す。戻り値は (完結文のリスト, 未完の残り)。

    空白だけの断片は捨てる。区切り文字が連続する場合（「！？」など）は 1 文にまとめる。
    小数点（``25.5``）と URL の中の ``.`` ``?`` は、文の区切りにしない。
    """
    sentences: list[str] = []
    start = 0
    i = 0
    n = len(buffer)
    while i < n:
        if (end := _url_end(buffer, i)) is not None:
            i = end
            continue
        if buffer[i] == "." and (run := _dot_run(buffer, i)) != (0, 0):
            if run[1] < 0:
                break  # 「..」で終わっている。3 つ目が来るかもしれない
            i = run[1]  # 「...」は間（ま）であって、文の終わりではない
            continue
        if buffer[i] in SENTENCE_END:
            decided = _is_end(buffer, i)
            if decided is None:
                break  # 続きを待つ（残りは次のチャンクと合わせて見る）
            if not decided:
                i += 1
                continue
            j = i + 1
            while j < n and buffer[j] in SENTENCE_END and buffer[j] != "\n":
                j += 1
            piece = buffer[start:j].strip()
            if piece:
                sentences.append(piece)
            start = i = j
        else:
            i += 1
    return sentences, buffer[start:]

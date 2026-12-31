"""応答テキストの文分割。"""

from __future__ import annotations

import pytest

from reachy_server.text import split_completed


@pytest.mark.parametrize(
    ("buffer", "sentences", "rest"),
    [
        ("", [], ""),
        ("こんにちは", [], "こんにちは"),
        ("おはよう。元気？今日は", ["おはよう。", "元気？"], "今日は"),
        ("えっ！？本当に", ["えっ！？"], "本当に"),  # 連続した区切りは 1 文
        ("一行目\n二行目\n", ["一行目", "二行目"], ""),
        ("。 。", ["。", "。"], ""),
        ("Hi! OK.", ["Hi!", "OK."], ""),
    ],
)
def test_split_completed(buffer: str, sentences: list[str], rest: str) -> None:
    assert split_completed(buffer) == (sentences, rest)


# ---------------------------------------------------------------- 小数点と URL（#66）


def test_decimal_points_do_not_split_sentences():
    assert split_completed("気温は25.5℃、風速は3.2km/h、湿度は60.5%だよ。次です") == (
        ["気温は25.5℃、風速は3.2km/h、湿度は60.5%だよ。"],
        "次です",
    )


def test_a_trailing_dot_after_a_digit_waits_for_the_next_chunk():
    done, rest = split_completed("気温は25.")
    assert done == [] and rest == "気温は25."
    assert split_completed(rest + "5度だよ。") == (["気温は25.5度だよ。"], "")
    # 数字のあとでも、文の終わりの「.」は次の文字が来れば区切る
    assert split_completed("気温は25. 次") == (["気温は25."], " 次")


def test_urls_are_not_split():
    done, rest = split_completed("見て https://example.com/a?b=1 これ。次")
    assert done == ["見て https://example.com/a?b=1 これ。"] and rest == "次"
    assert split_completed("https://example.com/a?b") == ([], "https://example.com/a?b")


def test_url_followed_by_a_fullwidth_stop():
    assert split_completed("https://example.com/a。次") == (["https://example.com/a。"], "次")


def test_numbered_list_markers_stay_with_their_items() -> None:
    done, rest = split_completed("1. りんご\n2. みかん\n3. ぶどう")
    assert done == ["1. りんご", "2. みかん"]
    assert rest == "3. ぶどう"


def test_list_marker_dot_at_chunk_end_waits() -> None:
    assert split_completed("1.") == ([], "1.")


def test_ascii_ellipsis_is_a_pause_not_a_sentence_end() -> None:
    done, rest = split_completed("うーん...そうだね...今日は晴れで...気温は25℃だよ。")
    assert done == ["うーん...そうだね...今日は晴れで...気温は25℃だよ。"]
    assert rest == ""


def test_two_dots_at_chunk_end_wait_for_the_third() -> None:
    assert split_completed("うーん..") == ([], "うーん..")
    assert split_completed("うーん...") == ([], "うーん...")

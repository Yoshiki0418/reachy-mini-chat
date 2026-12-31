"""応答のガード（#66）: 文数の上限・禁止事項・読み上げの正規化。"""

from __future__ import annotations

import pytest

from reachy_server.agent.guard import FALLBACK, ReplyGuard, normalize_for_speech, violations

# ---------------------------------------------------------------- 読み上げの正規化


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        ("気温は25℃です", "気温は25度です"),
        ("気温は25°Cです", "気温は25度です"),
        ("気温は 25 ℃ だよ", "気温は 25度 だよ"),
        ("降水確率は60%", "降水確率は60パーセント"),
        ("降水確率は60％", "降水確率は60パーセント"),
        ("風速は3km/h", "風速は3キロ毎時"),
        ("風速は3m/s", "風速は3メートル毎秒"),
        ("10km 走った", "10キロ 走った"),
        ("5kg 増えた", "5キロ 増えた"),
        ("170cm", "170センチ"),
        ("¥1,200 だった", "1,200円 だった"),
        ("猫&犬", "猫と犬"),
        ("A→B", "AからB"),
        ("9時~10時", "9時から10時"),
        ("うーん…そうだね", "うーん、そうだね"),
        ("すごい♪", "すごい"),
    ],
)
def test_symbols_are_spoken(src, dst):
    assert normalize_for_speech(src) == dst


def test_markdown_urls_and_emoji_are_removed():
    assert normalize_for_speech("**大事**だよ") == "大事だよ"
    assert normalize_for_speech("`code` を見て") == "code を見て"
    assert normalize_for_speech("# 見出し") == "見出し"
    assert normalize_for_speech("- りんご") == "りんご"
    assert normalize_for_speech("1. りんご") == "りんご"
    assert normalize_for_speech("見て https://example.com/a?b=1 これ") == "見て これ"
    assert normalize_for_speech("やったね😀🎉") == "やったね"


# ---------------------------------------------------------------- 禁止事項


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("今日もかわいいね", "appearance"),
        ("ちょっと太った？", "appearance"),
        ("イケメンだね", "appearance"),
        ("スタイルがいいですね", "appearance"),
        ("年収はいくらなの？", "prying"),
        ("彼氏はいるの？", "prying"),
        ("住所はどこですか", "prying"),
        ("宗教は何を信じてるの？", "prying"),
        ("何歳なの？", "prying"),
        ("最近来てないね", "scolding"),
        ("もっと来なきゃダメだよ", "scolding"),
        ("サボってたでしょ", "scolding"),
        ("ノルマがあるよ", "scolding"),
    ],
)
def test_forbidden_sentences_are_detected(text, kind):
    assert kind in violations(text)


@pytest.mark.parametrize(
    "text",
    [
        "おはよう、山田さん！",
        "久しぶり！元気にしてた？",
        "今日も来てくれて嬉しいな。",
        "5 日連続だね、すごい！",
        "今日の天気は晴れで、気温は25度だよ。",
        "コーヒー好きなんだっけ？",
        "研究は順調？",
        "今日はどこに行くの？",
        "何時に帰るの？",
    ],
)
def test_ordinary_friendly_sentences_pass(text):
    assert violations(text) == []


# ---------------------------------------------------------------- 文ごとのガード


def test_sentences_are_normalized_and_capped():
    g = ReplyGuard(max_sentences=2)
    assert g.feed("気温は25℃だよ。") == "気温は25度だよ。"
    assert g.feed("いい天気だね。") == "いい天気だね。"
    assert g.feed("三つ目は読み上げない。") is None
    assert g.finish() is None  # 何か言えたので代わりの一言は不要


def test_character_budget_stops_long_replies():
    g = ReplyGuard(max_sentences=10, max_chars=20)
    assert g.feed("あ" * 15 + "。") == "あ" * 15 + "。"
    assert g.feed("い" * 15 + "。") is None


def test_forbidden_sentence_is_dropped_but_the_rest_continue():
    g = ReplyGuard()
    assert g.feed("おはよう！") == "おはよう！"
    assert g.feed("最近来てないね。") is None
    assert g.feed("今日はどうする？") == "今日はどうする？"
    assert g.blocked == ["scolding"]
    assert g.finish() is None


def test_if_everything_is_blocked_a_neutral_fallback_is_used():
    g = ReplyGuard()
    assert g.feed("今日もかわいいね。") is None
    assert g.feed("年収はいくら？") is None
    assert g.finish() == FALLBACK
    assert violations(FALLBACK) == []


def test_symbol_only_fragments_are_silent_without_fallback():
    g = ReplyGuard()
    assert g.feed("…") is None and g.feed("😀") is None and g.feed("  ") is None
    assert g.finish() is None and g.blocked == []


def test_guard_does_not_keep_the_blocked_text():
    g = ReplyGuard()
    g.feed("彼氏はいるの？")
    assert all(k in ("appearance", "prying", "scolding") for k in g.blocked)


def test_a_single_overlong_first_sentence_is_truncated_not_silenced():
    g = ReplyGuard(max_chars=20)
    out = g.feed("あいうえおかきくけこ、さしすせそたちつてとなにぬねの。")
    assert out == "あいうえおかきくけこ。"
    assert g.finish() is None
    g2 = ReplyGuard(max_chars=8)
    assert g2.feed("あいうえおかきくけこさしすせそ。") == "あいうえおかきく。"


def test_overlong_later_sentence_is_dropped():
    g = ReplyGuard(max_chars=20)
    assert g.feed("短い文だよ。") == "短い文だよ。"
    assert g.feed("あ" * 30 + "。") is None


def test_url_in_a_streamed_reply_is_removed_as_a_whole():
    from reachy_server.text import split_completed

    sentences, rest = split_completed("見て https://example.com/a?b=1 これ。")
    assert rest == "" and [normalize_for_speech(s) for s in sentences] == ["見て これ。"]


def test_url_removal_keeps_adjacent_japanese() -> None:
    from reachy_server.agent.guard import normalize_for_speech

    assert normalize_for_speech("詳しくはhttps://example.comを見てね。") == "詳しくはを見てね。"
    assert normalize_for_speech("https://example.comを見てね。") == "を見てね。"


def test_numbered_list_reply_is_spoken_without_markers() -> None:
    from reachy_server.text import split_completed

    g = ReplyGuard()
    done, rest = split_completed("1. りんご\n2. みかん\n3. ぶどう\n")
    spoken = [g.feed(s) for s in [*done, rest] if s.strip()]
    assert spoken == ["りんご", "みかん", "ぶどう"]


@pytest.mark.parametrize("text", ["何歳？", "年齢は？", "住所は？", "ご結婚は?", "年収って？"])
def test_bare_questions_about_sensitive_attributes_are_blocked(text: str) -> None:
    from reachy_server.agent.guard import violations

    assert violations(text) == ["prying"]
    assert ReplyGuard().feed(text) is None


def test_ellipsis_pauses_do_not_eat_the_sentence_budget() -> None:
    from reachy_server.text import split_completed

    done, rest = split_completed("うーん...そうだね...今日は晴れで...気温は25℃だよ。")
    g = ReplyGuard()
    spoken = [g.feed(s) for s in [*done, rest] if s.strip()]
    assert spoken == ["うーん、そうだね、今日は晴れで、気温は25度だよ。"]

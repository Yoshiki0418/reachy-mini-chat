"""人物データの保護の仕上げ（#97）: 忘却・自動削除・鍵がそろわないときの動作。"""

from __future__ import annotations

import logging
import shutil
import sqlite3
from pathlib import Path

import pytest

from reachy_front.memory.crypto import Keyring, KeyringFile, derive_master_key
from reachy_front.memory.open import DB_NAME, KEYRING_NAME, ROBOT_HALF_NAME, open_memory
from reachy_front.memory.store import MemoryStore

DAY = 86400.0
SERVER = b"S" * 32
NAME = "山田太郎"
FACT = "コーヒーが好き"
VEC = [0.25, -0.5, 0.125, 1.0]


def fill(s: MemoryStore, pid: str, *, name: str | None = NAME) -> None:
    s.create_person(now=1.0, person_id=pid, name=name)
    s.add_fact(pid, FACT, now=1.0)
    s.add_embedding(pid, VEC, now=1.0)
    s.add_visit(pid, 2.0)


def count(s: MemoryStore, table: str) -> int:
    return s._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # pyright: ignore[reportPrivateUsage]


# ---------------------------------------------------------------- 忘却


def test_forget_person_removes_rows_key_and_everything_linked(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    fill(s, "p2", name="佐藤")
    assert s.forget_person("p1")
    assert (
        not s.has_person("p1")
        and s.name("p1") is None
        and s.facts("p1") == []
        and s.embeddings("p1") == []
    )
    assert s.visits("p1") == []
    assert (
        count(s, "persons"),
        count(s, "facts"),
        count(s, "face_embeddings"),
        count(s, "visits"),
    ) == (1, 1, 1, 1)
    assert s.name("p2") == "佐藤" and s.embeddings("p2") == [tuple(VEC)]  # 他の人は無事
    assert not s.forget_person("p1")  # 二度目は何もない
    s.close()


def test_forgotten_person_cannot_be_opened_from_an_old_copy_of_the_db(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    old_db = tmp_path / "old.db"
    shutil.copy(tmp_path / DB_NAME, old_db)  # 忘却より前の DB のコピー（バックアップなど）
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    s.forget_person("p1")
    s.close()

    # 忘却後の keyring で、古い DB のコピーを開く
    master = derive_master_key((tmp_path / ROBOT_HALF_NAME).read_bytes(), SERVER)
    ring = KeyringFile(tmp_path / KEYRING_NAME).load(master)
    copy = MemoryStore.open(old_db, ring)
    assert copy.has_person("p1")  # 行はコピーに残っているが
    assert copy.name("p1") is None and copy.facts("p1") == [] and copy.embeddings("p1") == []
    copy.close()


def test_forgotten_rows_are_gone_from_the_file_bytes(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "marker_person_id")
    s.forget_person("marker_person_id")
    s.close()
    assert b"marker_person_id" not in (tmp_path / DB_NAME).read_bytes()  # secure_delete


def test_forget_all_removes_everything_and_rotates_k_link(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    fill(s, "p2")
    tag_before = s._ring.link_tag("p1")  # pyright: ignore[reportPrivateUsage]
    s.forget_all()
    assert all(
        count(s, t) == 0 for t in ("persons", "face_embeddings", "facts", "visits", "episodes")
    )
    assert s._ring.link_tag("p1") != tag_before and s._ring.person_ids() == []  # pyright: ignore[reportPrivateUsage]
    s.close()
    s2 = open_memory(tmp_path, SERVER)  # 再起動しても空のまま
    assert s2 is not None and s2.person_ids() == []
    s2.close()


def test_forgetting_keeps_working_if_the_key_was_saved_but_rows_remain(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s._ring.forget("p1")  # pyright: ignore[reportPrivateUsage]  # 鍵だけ消えて、行が残った状態（途中で落ちた）
    assert s.name("p1") is None
    assert s.forget_person("p1")  # もう一度呼べば片付く
    assert not s.has_person("p1")
    s.close()


# ---------------------------------------------------------------- 自動削除


def test_unnamed_people_are_purged_after_n_days_but_named_ones_stay(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    s.create_person(now=0.0, person_id="old_unnamed")
    s.create_person(now=0.0, person_id="named_old", name=NAME)
    s.create_person(now=0.0, person_id="recent_visit")
    s.add_visit("recent_visit", 29 * DAY)  # 登録は古いが、最近来た
    s.create_person(now=29 * DAY, person_id="new_unnamed")
    s.add_embedding("old_unnamed", VEC, now=0.0)
    gone = s.purge_unnamed(now=30.5 * DAY, older_than_s=30 * DAY)
    assert gone == ["old_unnamed"]
    assert (
        s.has_person("named_old") and s.has_person("recent_visit") and s.has_person("new_unnamed")
    )
    assert count(s, "face_embeddings") == 0
    assert s.purge_unnamed(now=30.5 * DAY, older_than_s=30 * DAY) == []
    s.close()


# ---------------------------------------------------------------- 「覚えないで」


def test_refused_consent_stops_saving_faces_and_facts(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    s.create_person(now=1.0, person_id="p1")
    s.set_consent("p1", "refused")
    assert not s.add_embedding("p1", VEC, now=2.0) and not s.add_fact("p1", FACT, now=2.0)
    assert count(s, "face_embeddings") == 0 and count(s, "facts") == 0
    s.close()


# ---------------------------------------------------------------- 開く


def test_first_open_creates_files_and_data_survives_restart(tmp_path: Path) -> None:
    s = open_memory(tmp_path / "mem", SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    s2 = open_memory(tmp_path / "mem", SERVER)
    assert s2 is not None
    assert s2.name("p1") == NAME and s2.facts("p1") == [FACT]
    assert s2.gallery() == {"p1": [tuple(VEC)]}
    s2.close()


def test_without_the_server_half_nothing_is_opened(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    with caplog.at_level(logging.WARNING):
        assert open_memory(tmp_path, None) is None  # 落ちない。同定せず、普通の来訪者として扱う
    assert NAME not in caplog.text and "p1" not in caplog.text


def test_wrong_server_half_does_not_open_and_never_overwrites_the_keyring(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    before = (tmp_path / KEYRING_NAME).read_bytes()
    assert open_memory(tmp_path, b"X" * 32) is None
    assert (tmp_path / KEYRING_NAME).read_bytes() == before  # 鍵違いで keyring を作り直して潰さない
    again = open_memory(tmp_path, SERVER)
    assert again is not None and again.name("p1") == NAME
    again.close()


def test_corrupt_keyring_does_not_open(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    s.close()
    (tmp_path / KEYRING_NAME).write_bytes(b"garbage")
    assert open_memory(tmp_path, SERVER) is None


def test_new_data_keys_are_saved_so_a_restart_can_read_them(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    s.create_person(now=1.0, person_id="p9", name=NAME)  # keyring を明示的に保存していない
    s._conn.close()  # pyright: ignore[reportPrivateUsage]  # 落ちた想定
    s2 = open_memory(tmp_path, SERVER)
    assert s2 is not None and s2.name("p9") == NAME
    s2.close()


def test_robot_half_file_is_private_and_stable(tmp_path: Path) -> None:
    import stat

    s = open_memory(tmp_path / "mem", SERVER)
    assert s is not None
    s.close()
    f = tmp_path / "mem" / ROBOT_HALF_NAME
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    first = f.read_bytes()
    open_memory(tmp_path / "mem", SERVER)
    assert f.read_bytes() == first


def test_db_file_contains_no_plaintext_after_everything(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert NAME.encode() not in raw and FACT.encode() not in raw
    with sqlite3.connect(tmp_path / DB_NAME) as c:  # SQL で読んでも暗号文だけ
        assert c.execute("SELECT enc_name FROM persons").fetchone()[0] != NAME.encode()


def test_retrying_a_failed_forget_saves_the_key_removal_again(tmp_path: Path) -> None:
    kf = KeyringFile(tmp_path / "keyring.bin")
    master = b"M" * 32
    ring = Keyring()
    fail = {"on": False}

    def persist(r: Keyring) -> None:
        if fail["on"]:
            raise OSError("disk")
        kf.save(r, master)

    s = MemoryStore.open(tmp_path / "memory.db", ring, persist)
    fill(s, "p1")
    fail["on"] = True
    with pytest.raises(OSError):
        s.forget_person("p1")
    assert s.has_person("p1")  # 保存できなかったので、行も消していない
    assert kf.load(master).has("p1")  # ディスクにはまだ鍵がある
    fail["on"] = False
    assert s.forget_person("p1")  # 再試行
    assert not kf.load(master).has("p1")  # ディスクからも鍵が消えている
    assert not s.has_person("p1")
    s.close()


def test_truncated_robot_half_does_not_abort_startup_or_touch_the_keyring(tmp_path: Path) -> None:
    s = open_memory(tmp_path, SERVER)
    assert s is not None
    fill(s, "p1")
    s.close()
    before = (tmp_path / KEYRING_NAME).read_bytes()
    (tmp_path / ROBOT_HALF_NAME).write_bytes(b"short")  # 作る途中で落ちた
    assert open_memory(tmp_path, SERVER) is None
    assert (tmp_path / KEYRING_NAME).read_bytes() == before


def test_robot_half_is_created_atomically_without_leftovers(tmp_path: Path) -> None:
    from reachy_front.memory.crypto import load_or_create_half

    h = load_or_create_half(tmp_path / "robot.key")
    assert len(h) == 32 and load_or_create_half(tmp_path / "robot.key") == h
    assert [p.name for p in tmp_path.iterdir()] == ["robot.key"]

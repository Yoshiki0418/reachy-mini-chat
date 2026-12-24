"""人物データの暗号化の部品（#97 の前半）。"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from reachy_front.memory.crypto import (
    CryptoError,
    Keyring,
    KeyringError,
    KeyringFile,
    derive_master_key,
    make_aad,
    seal,
    unseal,
)

KEY = bytes(range(32))
OTHER = bytes(range(1, 33))
AAD = make_aad("facts", 7, "p_abc")


def test_seal_round_trip_and_randomized_nonce() -> None:
    a = seal(KEY, "こんにちは".encode(), AAD)
    b = seal(KEY, "こんにちは".encode(), AAD)
    assert a != b  # 同じ平文でも、暗号文は毎回違う
    assert unseal(KEY, a, AAD) == "こんにちは".encode()
    assert "こんにちは".encode() not in a


def test_wrong_key_or_corruption_fails_with_a_message_that_leaks_nothing() -> None:
    sealed = seal(KEY, b"secret-name", AAD)
    with pytest.raises(CryptoError) as e:
        unseal(OTHER, sealed, AAD)
    assert "secret-name" not in str(e.value)
    tampered = sealed[:-1] + bytes([sealed[-1] ^ 1])
    with pytest.raises(CryptoError):
        unseal(KEY, tampered, AAD)
    with pytest.raises(CryptoError):
        unseal(KEY, b"short", AAD)
    with pytest.raises(CryptoError):
        seal(b"too-short", b"x", AAD)


@pytest.mark.parametrize(
    "other",
    [
        make_aad("facts", 8, "p_abc"),  # 別の行
        make_aad("facts", 7, "p_xyz"),  # 別の人
        make_aad("episodes", 7, "p_abc"),  # 別のテーブル
        make_aad("facts", 7, None),
    ],
)
def test_moving_a_ciphertext_to_another_row_or_person_fails(other: bytes) -> None:
    sealed = seal(KEY, b"fact", AAD)
    with pytest.raises(CryptoError):
        unseal(KEY, sealed, other)


def test_aad_fields_cannot_be_confused_by_shifting_boundaries() -> None:
    assert make_aad("ab", "c", "d") != make_aad("a", "bc", "d")
    assert make_aad("a", "b", "cd") != make_aad("a", "bc", "d")


def test_master_key_needs_both_halves() -> None:
    r, s = b"R" * 32, b"S" * 32
    assert len(derive_master_key(r, s)) == 32
    assert derive_master_key(r, s) == derive_master_key(r, s)
    assert derive_master_key(r, s) != derive_master_key(
        r, b"T" * 32
    )  # サーバーの片割れが変われば別の鍵
    assert derive_master_key(r, s) != derive_master_key(b"Q" * 32, s)
    with pytest.raises(CryptoError):
        derive_master_key(r, b"")


# ---------------------------------------------------------------- keyring


def test_link_tag_is_stable_per_keyring_and_hides_the_person_id() -> None:
    ring = Keyring()
    assert ring.link_tag("p1") == ring.link_tag("p1")
    assert ring.link_tag("p1") != ring.link_tag("p2")
    assert ring.link_tag("p1") != Keyring().link_tag("p1")  # 鍵が違えば、同じ人でも違うタグ
    assert b"p1" not in ring.link_tag("p1")


def test_dek_is_per_person_and_forget_drops_it() -> None:
    ring = Keyring()
    assert ring.dek("p1") is None
    k1 = ring.dek("p1", create=True)
    assert k1 is not None and ring.dek("p1") == k1 and ring.dek("p2", create=True) != k1
    assert ring.forget("p1") and not ring.has("p1") and not ring.forget("p1")
    assert ring.person_ids() == ["p2"]


def test_repr_does_not_show_keys() -> None:
    ring = Keyring()
    k = ring.dek("p1", create=True)
    assert k is not None and k.hex() not in repr(ring) and "p1" not in repr(ring)


def test_keyring_file_round_trip_with_permissions(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keys" / "keyring.bin")
    ring = Keyring(generation=3)
    dek = ring.dek("p1", create=True)
    f.save(ring, KEY)
    assert stat.S_IMODE(f.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(f.path.parent.stat().st_mode) == 0o700
    loaded = f.load(KEY)
    assert loaded.generation == 3 and loaded.dek("p1") == dek
    assert loaded.link_tag("p1") == ring.link_tag("p1")


def test_keyring_file_has_no_plaintext_ids_or_keys(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    ring = Keyring()
    dek = ring.dek("p_visible_id", create=True)
    f.save(ring, KEY)
    raw = f.path.read_bytes()
    assert dek is not None and dek not in raw and dek.hex().encode() not in raw
    assert b"p_visible_id" not in raw and b"k_link" not in raw


def test_keyring_with_wrong_key_or_missing_file_does_not_crash(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    assert f.try_load(KEY) is None  # ファイルがない
    f.save(Keyring(), KEY)
    assert f.try_load(None) is None  # 鍵が欠けている
    assert f.try_load(OTHER) is None  # 鍵が違う
    with pytest.raises(KeyringError):
        f.load(OTHER)
    assert f.try_load(KEY) is not None


def test_keyring_file_rejects_garbage_and_header_tampering(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    f.path.write_bytes(b"not a keyring")
    assert f.try_load(KEY) is None
    f.save(Keyring(generation=1), KEY)
    blob = bytearray(f.path.read_bytes())
    blob[7] = 2  # 世代の書き換え（古い keyring を新しい世代に見せかける）
    f.path.write_bytes(bytes(blob))
    assert f.try_load(KEY) is None


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    f.save(Keyring(), KEY)
    before = f.path.read_bytes()
    ring2 = Keyring(generation=2)
    f.save(ring2, KEY)
    assert f.path.read_bytes() != before
    assert os.listdir(tmp_path) == ["keyring.bin"]


def test_save_failure_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    f.save(Keyring(generation=1), KEY)
    before = f.path.read_bytes()

    def boom(*a: object, **k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError):
        f.save(Keyring(generation=2), KEY)
    monkeypatch.undo()
    assert f.path.read_bytes() == before
    assert os.listdir(tmp_path) == ["keyring.bin"]  # 一時ファイルも残さない


def test_forgotten_person_cannot_be_opened_with_the_new_keyring(tmp_path: Path) -> None:
    f = KeyringFile(tmp_path / "keyring.bin")
    ring = Keyring()
    dek = ring.dek("p1", create=True)
    assert dek is not None
    sealed = seal(dek, b"name", make_aad("persons", 1, "p1"))
    ring.forget("p1")
    f.save(ring, KEY)
    assert f.load(KEY).dek("p1") is None  # 鍵がないので、DB に暗号文が残っていても開けない
    assert (
        unseal(dek, sealed, make_aad("persons", 1, "p1")) == b"name"
    )  # 古い鍵そのものは別問題（#99 で世代を替える）

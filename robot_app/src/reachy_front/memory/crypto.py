"""人物データの暗号化の部品（設計書 §3.7、#97）。

- ``seal`` / ``unseal``: AES-256-GCM。出力は ``nonce(12) ‖ 暗号文 ‖ タグ(16)``。AAD に
  「テーブル名・行 ID・person_id」（:func:`make_aad`）を入れるので、暗号文を別の行や別の人へ
  付け替えると、復号に失敗する
- :class:`Keyring`: ``k_link``（顔の行 → 人の対応を隠す鍵）と、人ごとのデータ鍵（DEK）。人を忘れる
  ときは、その人の DEK を捨てる（暗号消去）
- :class:`KeyringFile`: keyring をディスクへ。全体を AEAD で暗号化し、0600 のファイルへ
  一時ファイル＋rename で原子的に書く
- :func:`derive_master_key`: ロボットの片割れとサーバーの片割れから keyring の鍵を作る（HKDF）。
  片方だけでは作れない（#99 でサーバーの片割れの受け渡しを入れる）

**平文の鍵・名前・埋め込みをログや例外メッセージに出さない。**
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import struct
import tempfile
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

KEY_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
MIN_SEALED = NONCE_BYTES + TAG_BYTES


class CryptoError(Exception):
    """復号できない（鍵が違う・暗号文が壊れている・別の行へ付け替えられた）。内容は含めない。"""


class KeyringError(CryptoError):
    """keyring を開けない（ファイルがない・鍵が違う・壊れている）。"""


# ---------------------------------------------------------------- AEAD


def make_aad(table: str, row_id: int | str, person_id: str | None) -> bytes:
    """暗号文を、その行・その人にしか戻せないようにするための追加認証データ。

    各項目を長さ付きで並べるので、区切りの曖昧さで別の組み合わせが同じ AAD になることはない。
    """
    parts = (table, str(row_id), person_id if person_id is not None else "")
    out = b"reachy-memory/v1"
    for p in parts:
        b = p.encode("utf-8")
        out += struct.pack(">I", len(b)) + b
    return out


def seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    _check_key(key)
    nonce = secrets.token_bytes(NONCE_BYTES)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def unseal(key: bytes, sealed: bytes, aad: bytes) -> bytes:
    _check_key(key)
    if len(sealed) < MIN_SEALED:
        raise CryptoError("暗号文が短すぎる")
    try:
        return AESGCM(key).decrypt(sealed[:NONCE_BYTES], sealed[NONCE_BYTES:], aad)
    except InvalidTag:
        raise CryptoError("復号できない") from None


def _check_key(key: bytes) -> None:
    if len(key) != KEY_BYTES:
        raise CryptoError(f"鍵は {KEY_BYTES} バイト")


def derive_master_key(robot_half: bytes, server_half: bytes) -> bytes:
    """keyring の鍵。ロボットの片割れとサーバーの片割れの**両方**から作る。"""
    if len(robot_half) < 16 or len(server_half) < 16:
        raise CryptoError("鍵の片割れが短すぎる")
    return HKDF(
        algorithm=SHA256(),
        length=KEY_BYTES,
        salt=hashlib.sha256(b"reachy-memory/salt/v1" + server_half).digest(),
        info=b"reachy-memory/keyring/v1",
    ).derive(robot_half)


# ---------------------------------------------------------------- keyring


class Keyring:
    def __init__(
        self, k_link: bytes | None = None, deks: dict[str, bytes] | None = None, generation: int = 1
    ) -> None:
        self._k_link = k_link or secrets.token_bytes(KEY_BYTES)
        self._deks: dict[str, bytes] = dict(deks or {})
        self.generation = generation
        """サーバーの片割れの世代（#99）。"""

    def __repr__(self) -> str:  # 鍵の中身を、ログやデバッガに出さない
        return f"Keyring(people={len(self._deks)}, generation={self.generation})"

    def link_tag(self, person_id: str) -> bytes:
        """顔の行から person_id を引くための、鍵付きハッシュ。鍵がなければ、誰の行か分からない。"""
        return hmac.new(self._k_link, person_id.encode("utf-8"), hashlib.sha256).digest()

    def has(self, person_id: str) -> bool:
        return person_id in self._deks

    def dek(self, person_id: str, *, create: bool = False) -> bytes | None:
        """その人のデータ鍵。なければ None（``create=True`` なら作る）。"""
        key = self._deks.get(person_id)
        if key is None and create:
            key = self._deks[person_id] = secrets.token_bytes(KEY_BYTES)
        return key

    def forget(self, person_id: str) -> bool:
        """その人のデータ鍵を捨てる（暗号消去）。捨てたら True。"""
        return self._deks.pop(person_id, None) is not None

    def person_ids(self) -> list[str]:
        return sorted(self._deks)

    def clear(self) -> None:
        """全員のデータ鍵を捨て、``k_link`` も作り直す（全データの忘却）。"""
        self._deks.clear()
        self._k_link = secrets.token_bytes(KEY_BYTES)

    def _dump(self) -> bytes:
        return json.dumps(
            {
                "generation": self.generation,
                "k_link": self._k_link.hex(),
                "deks": {p: k.hex() for p, k in self._deks.items()},
            }
        ).encode()

    @classmethod
    def _load(cls, raw: bytes) -> Keyring:
        try:
            d = json.loads(raw)
            return cls(
                bytes.fromhex(d["k_link"]),
                {p: bytes.fromhex(k) for p, k in d["deks"].items()},
                int(d["generation"]),
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise KeyringError("keyring の中身が壊れている") from None


class KeyringFile:
    """keyring のファイル。形式: ``b"RKR1" ‖ 世代(uint32) ‖ seal(master, JSON, AAD=見出し)``。"""

    MAGIC = b"RKR1"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.is_file()

    def save(self, keyring: Keyring, master_key: bytes) -> None:
        """一時ファイルに書いて rename で置き換える（途中で電源が落ちても、古いか新しいかのどちらか）。"""
        header = self.MAGIC + struct.pack(">I", keyring.generation)
        blob = header + seal(master_key, keyring._dump(), header)  # pyright: ignore[reportPrivateUsage]
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        _fsync_dir(self.path.parent)

    def load(self, master_key: bytes) -> Keyring:
        try:
            blob = self.path.read_bytes()
        except OSError:
            raise KeyringError("keyring を読めない") from None
        header, body = blob[:8], blob[8:]
        if len(header) < 8 or header[:4] != self.MAGIC:
            raise KeyringError("keyring の形式が違う")
        try:
            raw = unseal(master_key, body, header)
        except CryptoError:
            raise KeyringError("keyring を開けない（鍵が違う、または壊れている）") from None
        ring = Keyring._load(raw)  # pyright: ignore[reportPrivateUsage]
        if ring.generation != struct.unpack(">I", header[4:])[0]:
            raise KeyringError("keyring の世代が合わない")
        return ring

    def try_load(self, master_key: bytes | None) -> Keyring | None:
        """鍵が欠けている・違う・ファイルがないときは None（落ちない。呼び出し側は「知らない人」として扱う）。"""
        if master_key is None or not self.exists():
            return None
        try:
            return self.load(master_key)
        except KeyringError:
            return None


def load_or_create_half(path: str | Path) -> bytes:
    """ロボットの鍵の片割れ（0600 のファイル）。なければ乱数で作る。バックアップしない。

    作るときは、一時ファイルに書いてから、名前を付ける（途中で落ちても、中途半端なファイルを残さない）。
    """
    p = Path(path)
    if p.is_file():
        return _read_half(p)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(KEY_BYTES))
            f.flush()
            os.fsync(f.fileno())
        with contextlib.suppress(FileExistsError):
            os.link(tmp, p)  # すでにあれば（同時に作られた）上書きせず、そちらを読む
    finally:
        Path(tmp).unlink(missing_ok=True)
    _fsync_dir(p.parent)
    return _read_half(p)


def _read_half(p: Path) -> bytes:
    data = p.read_bytes()
    if len(data) < 16:
        raise CryptoError("鍵の片割れのファイルが短すぎる")
    return data


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


__all__ = [
    "CryptoError",
    "Keyring",
    "KeyringError",
    "KeyringFile",
    "derive_master_key",
    "load_or_create_half",
    "make_aad",
    "seal",
    "unseal",
]

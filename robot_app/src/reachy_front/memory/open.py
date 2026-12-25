"""人物メモリを起動時に開く（#97）。鍵がそろわないときは、開かずに「知らない来訪者」として扱う。

- 鍵（keyring の鍵）は、ロボットの片割れとサーバーの片割れの**両方**から作る（:func:`derive_master_key`）。
  サーバーに繋がらず片割れがなければ、``None`` を返す = 人物データを開かない = 顔を同定しない
- keyring が**ある**のに開けないとき（鍵違い・壊れている）は、上書きせずに ``None``。
  keyring が**ない**ときだけ、新しく作る（初回）
- 返す ``MemoryStore`` は、新しい人のデータ鍵を作るたびに keyring を保存する
"""

from __future__ import annotations

import logging
from pathlib import Path

from .crypto import CryptoError, Keyring, KeyringFile, derive_master_key, load_or_create_half
from .store import MemoryStore

log = logging.getLogger(__name__)

DB_NAME = "memory.db"
KEYRING_NAME = "keyring.bin"
ROBOT_HALF_NAME = "robot.key"


def open_memory(directory: str | Path, server_half: bytes | None) -> MemoryStore | None:
    """``None`` のときは、人物データを使えない（顔の同定・名前の呼びかけをしない）。"""
    d = Path(directory)
    if server_half is None:
        log.warning("鍵の片割れがそろわないので、人物データを開かない")
        return None
    try:
        master = derive_master_key(load_or_create_half(d / ROBOT_HALF_NAME), server_half)
    except (CryptoError, OSError):
        log.warning("ロボットの鍵の片割れを読めない。人物データを開かない")
        return None  # keyring には触らない
    kf = KeyringFile(d / KEYRING_NAME)
    if kf.exists():
        ring = kf.try_load(master)
        if ring is None:
            log.warning("keyring を開けない（鍵違い、または壊れている）。人物データを開かない")
            return None
    else:
        ring = Keyring()
        kf.save(ring, master)
    return MemoryStore.open(d / DB_NAME, ring, lambda r: kf.save(r, master))


__all__ = ["DB_NAME", "KEYRING_NAME", "ROBOT_HALF_NAME", "open_memory"]

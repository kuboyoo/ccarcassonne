"""カルカソンヌ（基本72枚・2人対戦）のルールエンジン。docs/DESIGN.md を参照。"""

from ._core import (
    AWAIT_DRAW,
    AWAIT_MOVE,
    NUM_TYPES,
    OVER,
    START_TYPE,
    Game,
    Rng,
    pack_move,
    unpack_move,
)

__all__ = [
    "AWAIT_DRAW",
    "AWAIT_MOVE",
    "NUM_TYPES",
    "OVER",
    "START_TYPE",
    "Game",
    "Rng",
    "pack_move",
    "unpack_move",
]

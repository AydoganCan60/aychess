"""Otomatik oynatma: motorun en iyi hamlesini tahtada fare ile oynatır.

Tahta dikdörtgeni (masaüstü koordinatı), yön ve UCI hamlesi verilince kaynak
kareden hedef kareye sürükleme yapar. Gerçek fare girdisi ``pointer`` modülü
tarafından uinput üzerinden üretilir.
"""

from __future__ import annotations

import time

from .pointer import PointerError, UinputPointer

_FILES = "abcdefgh"


def square_center(rect: tuple[float, float, float, float], orientation: str, square: str) -> tuple[float, float]:
    """Cebirsel kare adını ('e2') masaüstü piksel merkezine çevirir."""
    if len(square) != 2 or square[0] not in _FILES or square[1] not in "12345678":
        raise ValueError(f"geçersiz kare: {square!r}")
    file = ord(square[0]) - ord("a")
    rank = int(square[1]) - 1
    if orientation == "white":
        col, row = file, 7 - rank
    else:
        col, row = 7 - file, rank
    x = rect[0] + (col + 0.5) * rect[2] / 8.0
    y = rect[1] + (row + 0.5) * rect[3] / 8.0
    return x, y


def move_points(
    rect: tuple[float, float, float, float], orientation: str, uci: str
) -> tuple[tuple[float, float], tuple[float, float]]:
    """UCI hamlesinin kaynak ve hedef kare merkezlerini döndürür."""
    return square_center(rect, orientation, uci[:2]), square_center(rect, orientation, uci[2:4])


class AutoPlayer:
    """Sanal işaretçiyi yönetir ve hamleleri sürükle-bırak ile oynatır."""

    def __init__(self, pointer_factory=UinputPointer):
        self._factory = pointer_factory
        self._pointer: UinputPointer | None = None

    @property
    def pointer(self) -> UinputPointer | None:
        return self._pointer

    def ensure_open(self, origin: tuple[float, float], size: tuple[float, float]) -> None:
        """İşaretçiyi (gerekirse) oluşturup açar; hata durumunda ``PointerError``."""
        if self._pointer is None:
            self._pointer = self._factory(origin=origin, size=size)
        self._pointer.open()

    def close(self) -> None:
        if self._pointer is not None:
            self._pointer.close()

    def play_move(self, rect: tuple[float, float, float, float], orientation: str, uci: str, mode: str = "drag") -> None:
        """Hamleyi tahtada oynatır.

        ``mode`` "drag" ise kaynaktan hedefe sürükler; "click" ise önce kaynak
        kareye sonra hedef kareye tıklar.
        """
        if len(uci) < 4:
            raise PointerError(f"geçersiz hamle: {uci!r}")
        if self._pointer is None or not self._pointer.opened:
            raise PointerError("sanal işaretçi açık değil")
        start, end = move_points(rect, orientation, uci)
        if mode == "click":
            self._pointer.click_at(start)
            time.sleep(0.08)
            self._pointer.click_at(end)
        else:
            self._pointer.drag(start, end)

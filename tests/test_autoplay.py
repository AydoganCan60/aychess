from __future__ import annotations

import pytest

from aychess.autoplay import AutoPlayer, move_points, square_center
from aychess.pointer import PointerError


class FakePointer:
    def __init__(self, origin=(0, 0), size=(1920, 1080)):
        self.origin = origin
        self.size = size
        self.opened = False
        self.drags: list[tuple] = []

    def open(self):
        self.opened = True

    def close(self):
        self.opened = False

    def drag(self, start, end):
        self.drags.append((start, end))


def test_square_center_orientations():
    rect = (100.0, 200.0, 800.0, 800.0)  # 100 px kare
    assert square_center(rect, "white", "a8") == (150.0, 250.0)  # sol üst
    assert square_center(rect, "white", "h1") == (850.0, 950.0)  # sağ alt
    # Siyah altta: tahta 180° döner.
    assert square_center(rect, "black", "a8") == (850.0, 950.0)
    assert square_center(rect, "black", "h1") == (150.0, 250.0)
    with pytest.raises(ValueError):
        square_center(rect, "white", "z9")


def test_move_points():
    rect = (0.0, 0.0, 800.0, 800.0)
    assert move_points(rect, "white", "e2e4") == ((450.0, 650.0), (450.0, 450.0))


def test_autoplayer_drag_with_factory():
    made = {}

    def factory(origin, size):
        made["origin"], made["size"] = origin, size
        return FakePointer(origin, size)

    ap = AutoPlayer(pointer_factory=factory)
    ap.ensure_open((0, 0), (1920, 1080))
    assert made == {"origin": (0, 0), "size": (1920, 1080)}
    assert ap.pointer.opened

    ap.play_move((0.0, 0.0, 800.0, 800.0), "white", "e2e4")
    assert ap.pointer.drags == [((450.0, 650.0), (450.0, 450.0))]

    ap.close()
    assert not ap.pointer.opened


def test_autoplayer_requires_open():
    ap = AutoPlayer(pointer_factory=FakePointer)
    with pytest.raises(PointerError):
        ap.play_move((0.0, 0.0, 800.0, 800.0), "white", "e2e4")


def test_autoplayer_rejects_short_move():
    ap = AutoPlayer(pointer_factory=FakePointer)
    ap.ensure_open((0, 0), (100, 100))
    with pytest.raises(PointerError):
        ap.play_move((0.0, 0.0, 800.0, 800.0), "white", "e2")

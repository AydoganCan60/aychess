from __future__ import annotations

import os
import struct

import pytest

from aychess import pointer as pointer_mod
from aychess.pointer import PointerError, UinputPointer, uinput_available

# struct input_event alanları: (tv_sec, tv_usec, type, code, value)
ABS_X, ABS_Y, BTN_LEFT = 0x00, 0x01, 0x110


def _events(writes):
    return [struct.unpack("llHHi", w)[2:] for w in writes]


class _FakeOs:
    """pointer.py'nin kullandığı os arayüzünü taklit eder (gerçek os'a dokunmadan)."""

    O_WRONLY = 1
    O_NONBLOCK = 2
    W_OK = 2

    def __init__(self, writes, open_error=None):
        self._writes = writes
        self._open_error = open_error
        self.path = self

    def exists(self, path):  # noqa: ARG002
        return True

    def access(self, path, mode):  # noqa: ARG002
        return True

    def open(self, path, flags):  # noqa: ARG002
        if self._open_error is not None:
            raise self._open_error
        return 7

    def close(self, fd):  # noqa: ARG002
        pass

    def write(self, fd, data):  # noqa: ARG002
        self._writes.append(data)
        return len(data)

    def strerror(self, err):
        return str(err)


class _FakeTime:
    @staticmethod
    def sleep(seconds):  # noqa: ARG002
        pass


def _patch(monkeypatch, writes, open_error=None):
    monkeypatch.setattr(pointer_mod, "os", _FakeOs(writes, open_error))
    monkeypatch.setattr(pointer_mod, "time", _FakeTime)
    monkeypatch.setattr(pointer_mod, "_ioctl", lambda fd, req, arg: None)


def test_uinput_available(monkeypatch, tmp_path):
    fake = tmp_path / "uinput"
    fake.write_text("")
    monkeypatch.setattr(pointer_mod, "_UINPUT", str(fake))
    assert uinput_available() is True
    monkeypatch.setattr(pointer_mod, "_UINPUT", str(tmp_path / "yok"))
    assert uinput_available() is False


def test_open_missing_device_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(pointer_mod, "_UINPUT", str(tmp_path / "yok"))
    with pytest.raises(PointerError):
        UinputPointer().open()


def test_open_oserror_raises(monkeypatch):
    _patch(monkeypatch, [], open_error=PermissionError("izin yok"))
    with pytest.raises(PointerError):
        UinputPointer().open()


def test_move_press_release_events(monkeypatch):
    writes: list[bytes] = []
    _patch(monkeypatch, writes)
    p = UinputPointer(origin=(0, 0), size=(1000, 500))
    p.open()
    assert p.opened

    writes.clear()
    p.move(100, 200)
    assert _events(writes) == [(3, ABS_X, 100), (3, ABS_Y, 200), (0, 0, 0)]

    writes.clear()
    p.press()
    p.release()
    assert _events(writes) == [(1, BTN_LEFT, 1), (0, 0, 0), (1, BTN_LEFT, 0), (0, 0, 0)]

    p.close()
    assert not p.opened


def test_move_applies_origin_and_clamps(monkeypatch):
    writes: list[bytes] = []
    _patch(monkeypatch, writes)
    p = UinputPointer(origin=(100, 50), size=(1000, 500))
    p.open()

    writes.clear()
    p.move(100, 50)  # orijin → (0, 0)
    assert _events(writes)[:2] == [(3, ABS_X, 0), (3, ABS_Y, 0)]

    writes.clear()
    p.move(9999, 9999)  # üst sınırlar → (w-1, h-1)
    assert _events(writes)[:2] == [(3, ABS_X, 999), (3, ABS_Y, 499)]

    writes.clear()
    p.move(-50, -50)  # alt sınır
    assert _events(writes)[:2] == [(3, ABS_X, 0), (3, ABS_Y, 0)]


def test_drag_sequence(monkeypatch):
    writes: list[bytes] = []
    _patch(monkeypatch, writes)
    p = UinputPointer(origin=(0, 0), size=(1000, 1000))
    p.open()
    writes.clear()
    p.drag((0.0, 0.0), (100.0, 0.0), steps=4, step_delay=0.0, settle=0.0)
    evs = _events(writes)
    assert evs[0] == (3, ABS_X, 0)  # başlangıca taşıma
    assert (1, BTN_LEFT, 1) in evs  # basma
    assert (1, BTN_LEFT, 0) in evs  # bırakma
    xs = [v for (t, c, v) in evs if t == 3 and c == ABS_X]
    assert xs[0] == 0 and xs[-1] == 100  # hedefe ulaşıldı


@pytest.mark.skipif(os.environ.get("AYCHESS_LIVE_TESTS") != "1", reason="AYCHESS_LIVE_TESTS=1 ile canlı test")
def test_live_pointer_open_close():
    """Gerçek /dev/uinput ile sanal işaretçi oluşturup yok eder (fare hareketi yok)."""
    if not uinput_available():
        pytest.skip("/dev/uinput yazılabilir değil (uinput grubu gerekir)")
    p = UinputPointer(origin=(0, 0), size=(1920, 1080))
    p.open()
    try:
        assert p.opened
    finally:
        p.close()
    assert not p.opened

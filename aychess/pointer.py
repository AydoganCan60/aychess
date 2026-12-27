"""Wayland/KDE için mutlak konumlu sanal fare işaretçisi (Linux uinput).

Wayland'de fare girdisi kompozitör tarafından yönetildiği için ``xdotool`` gibi
X11 araçları native pencerelerde çalışmaz. Bu modül ``/dev/uinput`` üzerinden
``EV_ABS`` (mutlak konum) eksenli bir sanal işaretçi oluşturur; böylece masaüstü
koordinatı verilerek tıklama ve sürükleme yapılabilir.

Gereksinim: kullanıcı ``uinput`` grubunda olmalı ve ``/dev/uinput`` yazılabilir
olmalıdır (``sudo usermod -aG uinput $USER`` ardından yeniden oturum açma).
"""

from __future__ import annotations

import ctypes
import os
import struct
import threading
import time

_UINPUT = "/dev/uinput"

# linux/uinput.h ioctl sabitleri.
_UI_SET_EVBIT = 0x40045564
_UI_SET_KEYBIT = 0x40045565
_UI_SET_ABSBIT = 0x40045567
_UI_DEV_SETUP = 0x405C5503
_UI_DEV_CREATE = 0x5501
_UI_DEV_DESTROY = 0x5502
_UI_ABS_SETUP = 0x401C5504

_EV_SYN = 0x00
_EV_KEY = 0x01
_EV_ABS = 0x03
_SYN_REPORT = 0x00
_ABS_X = 0x00
_ABS_Y = 0x01
_BTN_LEFT = 0x110
_BUS_USB = 0x03

# struct input_event (64-bit): timeval (2× long) + type + code + value.
_EVENT_FMT = "llHHi"

_libc = ctypes.CDLL(None, use_errno=True)


class PointerError(RuntimeError):
    """Sanal işaretçi oluşturulamadı ya da kullanılamadı."""


def _ioctl(fd: int, request: int, arg) -> None:
    if _libc.ioctl(fd, ctypes.c_ulong(request), arg) < 0:
        err = ctypes.get_errno()
        raise PointerError(f"ioctl(0x{request:x}) başarısız: {os.strerror(err)}")


def uinput_available() -> bool:
    """``/dev/uinput`` yazılabilir mi?"""
    return os.path.exists(_UINPUT) and os.access(_UINPUT, os.W_OK)


class UinputPointer:
    """Mutlak konumlu sanal fare: ``move`` / ``press`` / ``release`` / ``drag``."""

    def __init__(self, origin: tuple[float, float] = (0, 0), size: tuple[float, float] = (1920, 1080), name: str = "aychess-pointer"):
        self._ox, self._oy = int(origin[0]), int(origin[1])
        self._w = max(1, int(size[0]))
        self._h = max(1, int(size[1]))
        self._name = name
        self._fd: int | None = None
        self._lock = threading.RLock()

    # ---- Yaşam döngüsü ----------------------------------------------------

    @property
    def opened(self) -> bool:
        return self._fd is not None

    def open(self) -> None:
        with self._lock:
            if self._fd is not None:
                return
            if not os.path.exists(_UINPUT):
                raise PointerError("/dev/uinput bulunamadı")
            try:
                fd = os.open(_UINPUT, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                raise PointerError(f"/dev/uinput açılamadı: {exc}") from exc
            try:
                self._setup(fd)
            except PointerError:
                os.close(fd)
                raise
            self._fd = fd

    def _setup(self, fd: int) -> None:
        _ioctl(fd, _UI_SET_EVBIT, ctypes.c_int(_EV_KEY))
        _ioctl(fd, _UI_SET_EVBIT, ctypes.c_int(_EV_ABS))
        _ioctl(fd, _UI_SET_KEYBIT, ctypes.c_int(_BTN_LEFT))
        _ioctl(fd, _UI_SET_ABSBIT, ctypes.c_int(_ABS_X))
        _ioctl(fd, _UI_SET_ABSBIT, ctypes.c_int(_ABS_Y))
        for code, maximum in ((_ABS_X, self._w - 1), (_ABS_Y, self._h - 1)):
            buf = ctypes.create_string_buffer(struct.pack("H2xiiiiii", code, 0, 0, maximum, 0, 0, 0), 28)
            _ioctl(fd, _UI_ABS_SETUP, buf)
        setup = ctypes.create_string_buffer(
            struct.pack("HHHH80sI", _BUS_USB, 0x1234, 0x5678, 1, self._name.encode()[:79], 0),
            92,
        )
        _ioctl(fd, _UI_DEV_SETUP, setup)
        _ioctl(fd, _UI_DEV_CREATE, 0)
        # Cihazın kompozitöre kaydolması için kısa bekleme.
        time.sleep(0.12)

    def close(self) -> None:
        with self._lock:
            if self._fd is None:
                return
            fd, self._fd = self._fd, None
            try:
                _ioctl(fd, _UI_DEV_DESTROY, 0)
            except PointerError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "UinputPointer":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- Girdi ------------------------------------------------------------

    def _ensure(self) -> int:
        if self._fd is None:
            self.open()
        assert self._fd is not None
        return self._fd

    def _emit(self, fd: int, type_: int, code: int, value: int) -> None:
        os.write(fd, struct.pack(_EVENT_FMT, 0, 0, type_, code, value))

    def _syn(self, fd: int) -> None:
        self._emit(fd, _EV_SYN, _SYN_REPORT, 0)

    def move(self, x: float, y: float) -> None:
        """İmleci masaüstü koordinatına taşır."""
        with self._lock:
            fd = self._ensure()
            ax = max(0, min(self._w - 1, int(round(x - self._ox))))
            ay = max(0, min(self._h - 1, int(round(y - self._oy))))
            self._emit(fd, _EV_ABS, _ABS_X, ax)
            self._emit(fd, _EV_ABS, _ABS_Y, ay)
            self._syn(fd)

    def press(self) -> None:
        with self._lock:
            fd = self._ensure()
            self._emit(fd, _EV_KEY, _BTN_LEFT, 1)
            self._syn(fd)

    def release(self) -> None:
        with self._lock:
            fd = self._ensure()
            self._emit(fd, _EV_KEY, _BTN_LEFT, 0)
            self._syn(fd)

    def click(self) -> None:
        with self._lock:
            self.press()
            time.sleep(0.03)
            self.release()

    def click_at(self, x: float, y: float, *, settle: float = 0.05) -> None:
        """İmleci konuma taşıyıp sol tıklar."""
        with self._lock:
            self.move(x, y)
            time.sleep(settle)
            self.click()

    def drag(self, start: tuple[float, float], end: tuple[float, float], *, steps: int = 8, step_delay: float = 0.015, settle: float = 0.06) -> None:
        """``start`` noktasından ``end`` noktasına sol tuşla sürükler."""
        with self._lock:
            self.move(*start)
            time.sleep(settle)
            self.press()
            time.sleep(step_delay)
            for i in range(1, steps + 1):
                t = i / steps
                self.move(start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
                time.sleep(step_delay)
            time.sleep(settle)
            self.release()

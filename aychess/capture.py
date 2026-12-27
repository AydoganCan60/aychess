"""Ekran görüntüsü yakalama: KWin ScreenShot2 (Wayland) ve spectacle yedeği.

KWin'in ScreenShot2 DBus arayüzü görüntüyü bir UnixFd (boru) üzerinden ham
RGBA/RGBX olarak gönderir. Pencere yakalama (CaptureWindow) sayesinde
tarayıcı penceresi, üzerinde overlay açıkken bile ayrı ayrı yakalanabilir.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import dbus
except ImportError:  # dbus-python kurulu değilse yalnızca spectacle yedeği çalışır
    dbus = None  # type: ignore[assignment]

BUS_NAME = "org.kde.KWin"
OBJECT_PATH = "/org/kde/KWin/ScreenShot2"
INTERFACE = "org.kde.KWin.ScreenShot2"

# QImage format kodları (KWin bunları döndürür)
_FMT_RGBX8888 = 16
_FMT_RGBA8888 = 17
_FMT_RGBA8888_PREMULTIPLIED = 18


class CaptureError(RuntimeError):
    """Ekran görüntüsü alınamadı."""


@dataclass
class Capture:
    """Yakalanan tek kare görüntü."""

    rgb: np.ndarray  # (yükseklik, genişlik, 3) uint8, RGB
    scale: float  # KWin'in bildirdiği ölçek (piksel / mantıksal)
    backend: str  # "kwinshot" | "spectacle"
    elapsed_ms: float = 0.0

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])


def _decode(res: dict, data: bytes) -> np.ndarray:
    """ScreenShot2 sonucu + ham baytları RGB görüntüye çevirir."""
    width = int(res["width"])
    height = int(res["height"])
    stride = int(res["stride"])
    fmt = int(res["format"])
    if width <= 0 or height <= 0 or stride < width * 4:
        raise CaptureError(f"geçersiz görüntü boyutu: {width}x{height}, stride {stride}")
    if len(data) < stride * height:
        raise CaptureError(f"eksik görüntü verisi: {len(data)} < {stride * height}")
    buf = np.frombuffer(data, dtype=np.uint8, count=stride * height).reshape(height, stride)
    pixels = buf[:, : width * 4].reshape(height, width, 4)
    if fmt in (_FMT_RGBX8888, _FMT_RGBA8888):
        return pixels[:, :, :3].copy()
    if fmt == _FMT_RGBA8888_PREMULTIPLIED:
        # Alfa ile çarpılmış renkleri geri aç (pencere yakalamada alfa 255 ise
        # sonuç değişmez; yarı saydam pikseller doğru renge döner).
        alpha = pixels[:, :, 3:4].astype(np.float32)
        rgb = pixels[:, :, :3].astype(np.float32)
        safe = np.where(alpha > 0, alpha, 255.0)
        out = np.clip(rgb * 255.0 / safe, 0, 255).astype(np.uint8)
        return out
    raise CaptureError(f"desteklenmeyen görüntü biçimi: {fmt}")


def _read_pipe(fd: int, timeout_s: float = 10.0) -> bytes:
    """Boru okuma ucunu, yazıcı takılırsa sonsuza dek beklememek için zaman aşımıyla okur."""
    chunks: list[bytes] = []
    result: dict = {}

    def reader() -> None:
        try:
            with os.fdopen(fd, "rb", buffering=0) as fh:
                while True:
                    chunk = fh.read(1 << 20)
                    if not chunk:
                        break
                    chunks.append(chunk)
            result["data"] = b"".join(chunks)
        except OSError as exc:  # pragma: no cover - nadir G/Ç hatası
            result["error"] = exc

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise CaptureError("KWin görüntü verisini zamanında göndermedi")
    if "error" in result:
        raise CaptureError(f"görüntü okunamadı: {result['error']}")
    return result.get("data", b"")


def _kwin_capture(method: str, *args) -> Capture:
    if dbus is None:
        raise CaptureError("dbus-python kurulu değil")
    t0 = time.perf_counter()
    try:
        bus = dbus.SessionBus()
        obj = bus.get_object(BUS_NAME, OBJECT_PATH)
        iface = dbus.Interface(obj, INTERFACE)
    except dbus.DBusException as exc:
        raise CaptureError(f"KWin ScreenShot2 arayüzüne ulaşılamadı: {exc}") from exc

    rfd, wfd = os.pipe()
    opts = dbus.Dictionary(
        {"include-cursor": dbus.Boolean(False), "native-resolution": dbus.Boolean(False)},
        signature="sv",
    )
    try:
        res = getattr(iface, method)(*args, opts, dbus.types.UnixFd(wfd))
    except dbus.DBusException as exc:
        os.close(rfd)
        raise CaptureError(f"{method} başarısız: {exc.get_dbus_message() or exc}") from exc
    except Exception:
        os.close(rfd)
        raise
    finally:
        os.close(wfd)
    # DBus metodu dönmeden önce KWin borunun yazma ucunu kapatmış olabilir;
    # iki ucu da kapatmak için okuma tarafı _read_pipe içinde kapatılır.
    data = _read_pipe(rfd)
    rgb = _decode(res, data)
    elapsed = (time.perf_counter() - t0) * 1000.0
    try:
        scale = float(res.get("scale", 1.0))
    except (TypeError, ValueError):
        scale = 1.0
    return Capture(rgb=rgb, scale=scale, backend="kwinshot", elapsed_ms=elapsed)


def capture_workspace() -> Capture:
    """Tüm çalışma alanını (bütün monitörler) yakalar."""
    return _kwin_capture("CaptureWorkspace")


def capture_window(window_id: str) -> Capture:
    """Tek bir pencereyi (ör. tarayıcı) yakalar; window_id kdotool kimliğidir."""
    if not window_id or not window_id.startswith("{"):
        raise CaptureError(f"geçersiz pencere kimliği: {window_id!r}")
    return _kwin_capture("CaptureWindow", window_id)


def capture_spectacle() -> Capture:
    """Yedek yöntem: spectacle ile tüm çalışma alanını yakalar."""
    exe = shutil.which("spectacle")
    if not exe:
        raise CaptureError("spectacle bulunamadı")
    t0 = time.perf_counter()
    tmpdir = tempfile.mkdtemp(prefix="aychess-")
    out = Path(tmpdir) / "shot.png"
    try:
        proc = subprocess.run(
            [exe, "-b", "-n", "-f", "-o", str(out)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
            raise CaptureError("spectacle görüntü oluşturamadı")
        bgr = cv2.imread(str(out), cv2.IMREAD_COLOR)
        if bgr is None:
            raise CaptureError("spectacle çıktısı okunamadı")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except subprocess.TimeoutExpired as exc:
        raise CaptureError("spectacle zaman aşımına uğradı") from exc
    finally:
        try:
            out.unlink(missing_ok=True)
            Path(tmpdir).rmdir()
        except OSError:
            pass
    elapsed = (time.perf_counter() - t0) * 1000.0
    return Capture(rgb=rgb, scale=1.0, backend="spectacle", elapsed_ms=elapsed)


def capture_workspace_with_fallback() -> Capture:
    """Önce KWin ScreenShot2'yi dener, olmazsa spectacle yedeğine düşer."""
    try:
        return capture_workspace()
    except CaptureError:
        return capture_spectacle()

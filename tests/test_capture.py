from __future__ import annotations

import os

import numpy as np
import pytest

from aychess import capture as cap
from aychess.capture import Capture, CaptureError


def _pack(pixels: np.ndarray, pad: int = 0) -> bytes:
    """(H, W, 4) diziyi isteğe bağlı satır dolgusuyla ham baytlara çevirir."""
    h, w = pixels.shape[:2]
    stride = w * 4 + pad
    buf = np.zeros((h, stride), dtype=np.uint8)
    buf[:, : w * 4] = pixels.reshape(h, w * 4)
    return buf.tobytes()


def test_decode_rgbx_with_padding():
    h, w = 3, 5
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(w, dtype=np.uint8)[None, :] * 10
    pixels[..., 1] = np.arange(h, dtype=np.uint8)[:, None] * 20
    pixels[..., 2] = 200
    pixels[..., 3] = 7  # RGBX'te alfa önemsiz
    data = _pack(pixels, pad=12)
    res = {"width": w, "height": h, "stride": w * 4 + 12, "format": 16}
    rgb = cap._decode(res, data)
    assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
    assert np.array_equal(rgb, pixels[..., :3])
    # Dönen dizi veriden bağımsız (kopya) olmalı.
    assert not np.shares_memory(rgb, np.frombuffer(data, dtype=np.uint8))


def test_decode_rgba_ignores_alpha():
    pixels = np.full((2, 2, 4), 255, dtype=np.uint8)
    pixels[0, 0] = (10, 20, 30, 40)
    res = {"width": 2, "height": 2, "stride": 8, "format": 17}
    rgb = cap._decode(res, _pack(pixels))
    assert tuple(rgb[0, 0]) == (10, 20, 30)


def test_decode_premultiplied_unpremultiplies():
    pixels = np.zeros((1, 4, 4), dtype=np.uint8)
    pixels[0, 0] = (50, 100, 150, 128)  # yarı saydam
    pixels[0, 1] = (10, 20, 30, 255)  # opak: değişmemeli
    pixels[0, 2] = (0, 0, 0, 0)  # tam saydam: sıfır bölme olmamalı
    pixels[0, 3] = (200, 100, 50, 100)  # 255'i aşan geri açma kırpılmalı
    res = {"width": 4, "height": 1, "stride": 16, "format": 18}
    rgb = cap._decode(res, _pack(pixels))
    assert tuple(rgb[0, 0]) == (100, 199, 255) or np.allclose(rgb[0, 0], (100, 199, 255), atol=1)
    assert tuple(rgb[0, 1]) == (10, 20, 30)
    assert tuple(rgb[0, 2]) == (0, 0, 0)
    assert tuple(rgb[0, 3]) == (255, 255, 128) or np.allclose(rgb[0, 3], (255, 255, 128), atol=2)


def test_decode_rejects_bad_input():
    with pytest.raises(CaptureError):
        cap._decode({"width": 4, "height": 2, "stride": 16, "format": 16}, b"\x00" * 10)
    with pytest.raises(CaptureError):
        cap._decode({"width": 4, "height": 2, "stride": 8, "format": 16}, b"\x00" * 16)
    with pytest.raises(CaptureError):
        cap._decode({"width": 0, "height": 2, "stride": 16, "format": 16}, b"")
    with pytest.raises(CaptureError):
        cap._decode({"width": 1, "height": 1, "stride": 4, "format": 99}, b"\x00" * 4)


def test_capture_dataclass_helpers():
    c = Capture(rgb=np.zeros((480, 640, 3), dtype=np.uint8), scale=1.0, backend="kwinshot")
    assert (c.width, c.height) == (640, 480)
    assert c.elapsed_ms == 0.0


def test_capture_window_validates_id():
    with pytest.raises(CaptureError):
        cap.capture_window("")
    with pytest.raises(CaptureError):
        cap.capture_window("gecersiz-id")
    with pytest.raises(CaptureError):
        cap.capture_window("anahtar-kelime{degil}")


def test_read_pipe_returns_data_and_times_out():
    r, w = os.pipe()
    os.write(w, b"merhaba")
    os.close(w)
    assert cap._read_pipe(r, timeout_s=2.0) == b"merhaba"

    r2, w2 = os.pipe()
    try:
        with pytest.raises(CaptureError):
            cap._read_pipe(r2, timeout_s=0.1)
    finally:
        os.close(w2)
        os.close(r2)


live = pytest.mark.skipif(os.environ.get("AYCHESS_LIVE_TESTS") != "1", reason="AYCHESS_LIVE_TESTS=1 ile canlı test")


@live
def test_live_capture_workspace():
    shot = cap.capture_workspace()
    assert shot.backend == "kwinshot"
    assert shot.rgb.ndim == 3 and shot.rgb.shape[2] == 3 and shot.rgb.dtype == np.uint8
    assert shot.width >= 1280 and shot.height >= 720
    assert shot.elapsed_ms > 0
    # Görüntü tamamen tek renk olmamalı (gerçek masaüstü).
    assert float(shot.rgb.std()) > 1.0


@live
def test_live_workspace_with_fallback():
    shot = cap.capture_workspace_with_fallback()
    assert shot.backend in ("kwinshot", "spectacle")
    assert shot.width >= 1280 and shot.height >= 720

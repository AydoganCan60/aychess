"""Pencere bilgisi ve kontrolü için kdotool sarmalayıcısı.

Wayland'da uygulamalar diğer pencerelerin konumunu okuyamaz; KWin'in
betik arayüzünü kullanan kdotool bu boşluğu doldurur (pencere listesi,
konum, etkinleştirme). kdotool yoksa fonksiyonlar güvenli biçimde boş
sonuç döndürür / sessizce başarısız olur.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass

# Tarayıcı pencere sınıfları (kdotool --class eşleşmesi büyük/küçük harf duyarsız
# düzenli ifade arar).
BROWSER_CLASS_PATTERN = "firefox|chromium|chrome|brave|vivaldi|opera|microsoft-edge|librewolf|waterfox|zen"

_POS_RE = re.compile(r"Position:\s*(-?[\d.]+),(-?[\d.]+)")
_GEOM_RE = re.compile(r"Geometry:\s*([\d.]+)x([\d.]+)")


@dataclass(frozen=True)
class WindowInfo:
    """Bir üst düzey pencerenin kimliği, sınıfı ve mantıksal masaüstü geometrisi."""

    id: str
    title: str
    class_name: str
    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0


def kdotool_available() -> bool:
    return shutil.which("kdotool") is not None


def _kdotool(*args: str, timeout: float = 2.0) -> str | None:
    exe = shutil.which("kdotool")
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def active_window() -> str | None:
    """Etkin pencerenin kimliği ({uuid}) ya da None."""
    out = _kdotool("getactivewindow")
    if not out:
        return None
    value = out.strip().splitlines()[0].strip() if out.strip() else ""
    return value if value.startswith("{") else None


def activate_window(window_id: str) -> bool:
    """Pencereyi etkinleştirir (odağı geri vermek için kullanılır)."""
    if not window_id or not window_id.startswith("{"):
        return False
    return _kdotool("windowactivate", window_id) is not None


def window_move(window_id: str, x: int, y: int) -> bool:
    """Pencereyi mantıksal masaüstü koordinatına taşır."""
    if not window_id or not window_id.startswith("{"):
        return False
    return _kdotool("windowmove", window_id, str(int(x)), str(int(y))) is not None


def set_always_on_top(window_id: str, enabled: bool) -> bool:
    """Pencereyi KWin'de 'her zaman üstte' (ABOVE) yapar ya da kaldırır.

    Wayland'da pencere yığın sırası yalnızca kompozitör tarafından
    yönetildiği için Qt bayrağı yerine KWin'in kendi ``windowstate``
    komutu kullanılır; böylece başka bir pencere (örn. Firefox) odaklansa
    bile pencere üstte kalır.
    """
    if not window_id or not window_id.startswith("{"):
        return False
    action = "--add" if enabled else "--remove"
    return _kdotool("windowstate", action, "above", window_id) is not None


def search_windows(pattern: str, *, by_class: bool = True, by_name: bool = False) -> list[str]:
    """Desene uyan pencere kimliklerini üstten alta yığın sırasına yakın döndürür."""
    args = ["search"]
    if by_name:
        args.append("--name")
    if by_class:
        args.append("--class")
    if not by_class and not by_name:
        args.append("--name")
    args.append(pattern)
    out = _kdotool(*args)
    if not out:
        return []
    return [line.strip() for line in out.splitlines() if line.strip().startswith("{")]


def window_info(window_id: str, title: bool = True, class_name: bool = True) -> WindowInfo | None:
    """Tek pencerenin bilgilerini okur; pencere yoksa None."""
    geo = _kdotool("getwindowgeometry", window_id)
    if not geo:
        return None
    pos = _POS_RE.search(geo)
    geom = _GEOM_RE.search(geo)
    if not pos or not geom:
        return None
    cls = (_kdotool("getwindowclassname", window_id) or "").strip() if class_name else ""
    name = (_kdotool("getwindowname", window_id) or "").strip() if title else ""
    return WindowInfo(
        id=window_id,
        title=name,
        class_name=cls,
        x=float(pos.group(1)),
        y=float(pos.group(2)),
        width=float(geom.group(1)),
        height=float(geom.group(2)),
    )


def browser_windows(min_width: float = 480.0, min_height: float = 360.0) -> list[WindowInfo]:
    """Görünür tarayıcı pencerelerini alana göre büyükten küçüğe sıralar.

    1x1 yardımcı pencereler, ekran dışına taşanlar ve küçük pencereler elenir.
    """
    found: list[WindowInfo] = []
    seen: set[str] = set()
    for wid in search_windows(BROWSER_CLASS_PATTERN, by_class=True):
        if wid in seen:
            continue
        seen.add(wid)
        info = window_info(wid)
        if info is None:
            continue
        if info.width < min_width or info.height < min_height:
            continue
        # Tamamen ekran dışında mı? (kabaca: sağ/alt sınırı 0'ın gerisinde ya da
        # sol/üst sınırı negatif ofsetli yardımcı pencereler)
        if info.x + info.width <= 0 or info.y + info.height <= 0:
            continue
        if info.x < -info.width + 50 or info.y < -info.height + 50:
            continue
        found.append(info)
    found.sort(key=lambda w: w.area, reverse=True)
    return found


def panel_window_id(title_prefix: str = "aychess") -> str | None:
    """Başlığı verilen önekle başlayan ilk pencere (panelimiz) kimliği."""
    for wid in search_windows("^" + re.escape(title_prefix), by_class=False, by_name=True) or []:
        return wid
    return None


class WindowCache:
    """Pencere bilgilerini kısa süre önbelleğe alır (her taramada kdotool çağırmamak için)."""

    def __init__(self, ttl_s: float = 4.0):
        self.ttl_s = ttl_s
        self._windows: list[WindowInfo] = []
        self._stamp = 0.0

    def browsers(self, force: bool = False) -> list[WindowInfo]:
        now = time.monotonic()
        if force or now - self._stamp > self.ttl_s:
            self._windows = browser_windows()
            self._stamp = now
        return list(self._windows)

    def invalidate(self) -> None:
        self._stamp = 0.0

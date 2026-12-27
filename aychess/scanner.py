"""Arka plan tarayıcı: ekran görüntüsü → tahta okuma → oyun durumu.

Tarayıcı ayrı bir iş parçacığında çalışır; Qt'ye doğrudan dokunmaz. Sonuçlar
callback'lerle (uygulamada Qt sinyalleri) ana iş parçacığına iletilir.

Akış:
1. Yakalama: önce tarayıcı penceresi (KWin CaptureWindow). ``auto`` modunda
   tarayıcıda tahta yoksa tüm çalışma alanı yakalanır; bu sırada overlay
   ``before_workspace``/``after_workspace`` kancalarıyla geçici boşaltılır.
2. Okuma: tahta dikdörtgeni + taş tanıma + son hamle vurgusu (``recognizer``).
3. Kararlılık: yeni yerleşim iki ardışık taramada aynı görülmeden kabul
   edilmez (taş sürükleme/anime ara kareleri elenir).
4. Oyun durumu: ``GameTracker`` yerleşimi legal hamlelerle takip edip FEN,
   sıra, rok ve en passant haklarını üretir.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .board_detect import BoardRect, detect_board
from .capture import CaptureError, capture_window, capture_workspace_with_fallback
from .gamestate import GameTracker, PositionUpdate
from .pieces import PieceLibrary
from .recognizer import BoardRead, recognize_board
from .wininfo import WindowCache, WindowInfo, window_info

# Yeni yerleşimin kabul edilmesi için gereken ardışık aynı okuma sayısı.
CONFIRM_READS = 2
# Önbellekteki pencerede tahta art arda bu kadar bulunamazsa pencere seçimi yenilenir.
WINDOW_MISS_LIMIT = 3
# Tahta bu kadar taramadır bulunamazsa panel/overlay "tahta yok" durumuna geçer.
BOARD_MISS_LIMIT = 3


@dataclass
class ScanPayload:
    """Kabul edilmiş tek tarama sonucu (ana iş parçacığına iletilir)."""

    read: BoardRead
    update: PositionUpdate
    desktop_rect: tuple[float, float, float, float]  # masaüstü mantıksal koordinatı (x, y, w, h)
    image: np.ndarray  # yakalanan tam görüntü (RGB)
    source: str  # "window" | "workspace"
    window: WindowInfo | None
    elapsed_ms: float


@dataclass
class _Acquired:
    read: BoardRead
    image: np.ndarray
    source: str
    window: WindowInfo | None
    desktop_rect: tuple[float, float, float, float]


class ScanWorker(threading.Thread):
    """Ekranı sürekli tarayan arka plan iş parçacığı."""

    def __init__(
        self,
        config,
        library: PieceLibrary,
        *,
        emit_result: Callable[[ScanPayload], None],
        emit_status: Callable[[str, str], None],
        emit_board_lost: Callable[[str], None],
        before_workspace: Callable[[], None] | None = None,
        after_workspace: Callable[[], None] | None = None,
        desktop_union: Callable[[], tuple[float, float, float, float]] | None = None,
    ):
        super().__init__(name="aychess-scanner", daemon=True)
        self.config = config
        self.library = library
        self._emit_result = emit_result
        self._emit_status = emit_status
        self._emit_board_lost = emit_board_lost
        self._before_workspace = before_workspace
        self._after_workspace = after_workspace
        self._desktop_union = desktop_union or (lambda: (0.0, 0.0, 0.0, 0.0))
        self._stop_event = threading.Event()

        self.tracker = GameTracker()
        self._win_cache = WindowCache()
        self._window: WindowInfo | None = None
        self._window_stamp = 0.0
        self._window_misses = 0
        self._set_hint: str | None = None
        self._pending: tuple[str, str | None, str | None] | None = None
        self._pending_count = 0
        self._confirmed_placement: str | None = None
        self._miss_count = 0
        self._had_board = False
        self._last_status: tuple[str, str] | None = None

    # ---- Dış kontrol ------------------------------------------------------

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    # ---- Yardımcılar ------------------------------------------------------

    def _status(self, text: str, kind: str = "info") -> None:
        if self._last_status != (text, kind):
            self._last_status = (text, kind)
            self._emit_status(text, kind)

    def _reset_tracking(self) -> None:
        self.tracker.reset()
        self._pending = None
        self._pending_count = 0
        self._confirmed_placement = None
        self._miss_count = 0

    def _sleep_remaining(self, started: float, interval_ms: int) -> None:
        remaining = interval_ms / 1000.0 - (time.perf_counter() - started)
        if remaining > 0:
            self._stop_event.wait(remaining)

    # ---- Yakalama ve okuma ------------------------------------------------

    def _refresh_window(self, win: WindowInfo, max_age_s: float = 1.5) -> WindowInfo:
        now = time.monotonic()
        if now - self._window_stamp < max_age_s:
            return win
        fresh = window_info(win.id, title=False, class_name=False)
        self._window_stamp = now
        if fresh is not None:
            merged = WindowInfo(
                id=win.id,
                title=win.title,
                class_name=win.class_name,
                x=fresh.x,
                y=fresh.y,
                width=fresh.width,
                height=fresh.height,
            )
            return merged
        return win

    def _map_window_rect(self, win: WindowInfo, rect: BoardRect, img_shape) -> tuple[float, float, float, float]:
        img_h, img_w = img_shape[:2]
        sx = win.width / img_w if img_w else 1.0
        sy = win.height / img_h if img_h else 1.0
        return (win.x + rect.x * sx, win.y + rect.y * sy, rect.w * sx, rect.h * sy)

    def _map_workspace_rect(self, rect: BoardRect, img_shape) -> tuple[float, float, float, float]:
        ux, uy, uw, uh = self._desktop_union()
        img_h, img_w = img_shape[:2]
        sx = uw / img_w if img_w and uw > 0 else 1.0
        sy = uh / img_h if img_h and uh > 0 else 1.0
        return (ux + rect.x * sx, uy + rect.y * sy, rect.w * sx, rect.h * sy)

    def _try_window(self, win: WindowInfo, cfg) -> _Acquired | None:
        try:
            cap = capture_window(win.id)
        except CaptureError:
            return None
        img = cap.rgb
        if detect_board(img) is None:
            return None
        read = recognize_board(img, cfg.orientation, self.library, set_hint=self._set_hint)
        if read is None:
            return None
        fresh = self._refresh_window(win)
        return _Acquired(
            read=read,
            image=img,
            source="window",
            window=fresh,
            desktop_rect=self._map_window_rect(fresh, read.rect, img.shape),
        )

    def _acquire(self, cfg) -> _Acquired | None:
        mode = cfg.capture_mode
        if mode in ("auto", "window"):
            if self._window is not None:
                got = self._try_window(self._window, cfg)
                if got is not None:
                    self._window_misses = 0
                    self._window = got.window
                    return got
                self._window_misses += 1
                if self._window_misses >= WINDOW_MISS_LIMIT:
                    self._window = None
                    self._window_stamp = 0.0
                    self._window_misses = 0
                    self._win_cache.invalidate()
            else:
                candidates = self._win_cache.browsers(force=True)[:4]
                for win in candidates:
                    got = self._try_window(win, cfg)
                    if got is not None:
                        self._window = got.window
                        self._window_stamp = time.monotonic()
                        self._window_misses = 0
                        return got
            if mode == "window":
                return None

        # auto yedeği ya da workspace: tüm çalışma alanı
        if self._before_workspace is not None:
            self._before_workspace()
        try:
            cap = capture_workspace_with_fallback()
        finally:
            if self._after_workspace is not None:
                self._after_workspace()
        img = cap.rgb
        if detect_board(img) is None:
            return None
        read = recognize_board(img, cfg.orientation, self.library, set_hint=self._set_hint)
        if read is None:
            return None
        return _Acquired(
            read=read,
            image=img,
            source="workspace",
            window=None,
            desktop_rect=self._map_workspace_rect(read.rect, img.shape),
        )

    # ---- Ana döngü --------------------------------------------------------

    def run(self) -> None:
        last_orientation = self.config.orientation
        last_mode = self.config.capture_mode
        while not self._stop_event.is_set():
            cfg = self.config
            started = time.perf_counter()
            try:
                if cfg.orientation != last_orientation:
                    self._reset_tracking()
                    last_orientation = cfg.orientation
                if cfg.capture_mode != last_mode:
                    self._window = None
                    self._window_stamp = 0.0
                    self._window_misses = 0
                    self._win_cache.invalidate()
                    last_mode = cfg.capture_mode
                if not cfg.enabled:
                    self._stop_event.wait(0.12)
                    continue

                acquired = self._acquire(cfg)
                if acquired is None:
                    self._handle_miss("Tahta bulunamadı (tarayıcıda satranç tahtası açık mı?)")
                    self._sleep_remaining(started, cfg.scan_interval_ms)
                    continue

                read = acquired.read
                if not read.valid:
                    self._handle_invalid_read()
                    self._sleep_remaining(started, cfg.scan_interval_ms)
                    continue

                # Geçerli okuma: kayıp sayacı sıfırlanır.
                self._miss_count = 0
                self._had_board = True
                self._last_status = None  # bir sonraki uyarı yeniden gösterilebilsin

                if not self._confirm(read):
                    self._sleep_remaining(started, cfg.scan_interval_ms)
                    continue

                update = self.tracker.update(read.placement, read.turn_hint, read.ep_hint)
                if update is None:
                    # Taş sürükleme sırasındaki geçici durum: yok say.
                    self._sleep_remaining(started, cfg.scan_interval_ms)
                    continue
                self._confirmed_placement = read.placement
                self._set_hint = read.piece_set
                payload = ScanPayload(
                    read=read,
                    update=update,
                    desktop_rect=acquired.desktop_rect,
                    image=acquired.image,
                    source=acquired.source,
                    window=acquired.window,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
                if not self._stop_event.is_set():
                    self._emit_result(payload)
            except Exception as exc:  # çalışanı asla sessizce öldürme
                self._status(f"Tarama hatası: {exc}", "error")
                self._stop_event.wait(0.8)
            self._sleep_remaining(started, cfg.scan_interval_ms)

    def _confirm(self, read: BoardRead) -> bool:
        """Yeni yerleşimin kararlı (CONFIRM_READS kez aynı) olup olmadığını denetler."""
        if self.tracker.current is None or read.placement == self._confirmed_placement:
            self._pending = None
            self._pending_count = 0
            return True
        key = (read.placement, read.turn_hint, read.ep_hint)
        if self._pending is not None and self._pending[0] == read.placement:
            self._pending = key
            self._pending_count += 1
        else:
            self._pending = key
            self._pending_count = 1
        if self._pending_count >= CONFIRM_READS:
            self._pending = None
            self._pending_count = 0
            return True
        return False

    def _handle_miss(self, reason: str) -> None:
        self._miss_count += 1
        if self._miss_count == 2:
            self._status("Tahta aranıyor…", "warn")
        if self._had_board and self._miss_count >= BOARD_MISS_LIMIT:
            self._had_board = False
            self._pending = None
            self._pending_count = 0
            if not self._stop_event.is_set():
                self._emit_board_lost(reason)

    def _handle_invalid_read(self) -> None:
        self._miss_count += 1
        if self._miss_count == 2:
            self._status("Tahta okunamadı — tahta yönünü deneyin", "warn")
        if self._had_board and self._miss_count >= BOARD_MISS_LIMIT:
            self._had_board = False
            self._pending = None
            self._pending_count = 0
            if not self._stop_event.is_set():
                self._emit_board_lost("Tahta okunamadı (tahta yönü ayarını deneyin)")

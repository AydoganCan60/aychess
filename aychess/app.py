"""Uygulama koordinasyonu: panel + overlay + tarayıcı + Stockfish.

İş parçacıkları
---------------
- Ana (Qt) iş parçacığı: tüm widget'lar, overlay, motor callback'lerinin
  işlenmesi. Tarayıcı ve motor buradan sinyallerle beslenir.
- ``ScanWorker``: ekran görüntüsü, tahta okuma, oyun durumu takibi.
- ``EngineService``: Stockfish analizi; eski istekler yeni pozisyon gelince
  durdurulur ve sıra numarasıyla elenir.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable

import chess
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from . import wininfo
from .autoplay import AutoPlayer
from .book import load_book
from .config import Config, load_config, save_config
from .engine import Analysis, EngineService, Line
from .overlay import OverlayWindow
from .panel import Panel
from .pieces import PieceLibrary
from .pointer import PointerError
from .scanner import ScanPayload, ScanWorker


def game_result_text(fen: str) -> str | None:
    """Pozisyon oyun sonuysa Türkçe sonuç metni, değilse None."""
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if board.is_checkmate():
        return "Mat — Beyaz kazandı" if board.turn == chess.BLACK else "Mat — Siyah kazandı"
    if board.is_stalemate():
        return "Pat — beraberlik"
    if board.is_insufficient_material():
        return "Yetersiz materyal — beraberlik"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "Beraberlik (50 hamle / tekrar)"
    return None


def _short_result(game_text: str | None) -> str:
    if not game_text:
        return ""
    if game_text.startswith("Mat"):
        return "Mat"
    if game_text.startswith("Pat"):
        return "Pat"
    return "Beraberlik"


def hide_opponent_lines(cfg: Config, turn: str | None) -> bool:
    """Rakip sırasındayken motor okları gizlenmeli mi?

    Kullanıcının rengi tahta yönüdür (alttaki taraf). ``show_opponent_move``
    kapalıyken sıra rakipteyse oklar çizilmez; sıra kullanıcıya gelince
    yeniden gösterilir.
    """
    if cfg.show_opponent_move:
        return False
    user_turn = "w" if cfg.orientation == "white" else "b"
    return turn != user_turn


class _Bridge(QObject):
    """Arka plan iş parçacıklarından ana iş parçacığına sinyaller."""

    scan_result = Signal(object)  # ScanPayload
    status = Signal(str, str)
    board_lost = Signal(str)
    analysis_ready = Signal(object)  # Analysis
    hide_for_capture = Signal()
    restore_after_capture = Signal()
    auto_play_failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.hide_done = threading.Event()


class App(QObject):
    """Uygulamanın ana denetleyicisi."""

    def __init__(self, qapp: QApplication, cfg: Config | None = None):
        super().__init__()
        self.qapp = qapp
        self.cfg = (cfg or load_config()).normalized()
        self._closing = False
        self._union: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._panel_placed = False

        self.last_payload: ScanPayload | None = None
        self.current_fen: str | None = None
        self.analysis: Analysis | None = None
        self._game_text: str | None = None
        self._req_seq: int | None = None

        self.autoplayer = AutoPlayer()
        self._auto_playing = False
        self._auto_played_fen: str | None = None
        self._auto_play_time = 0.0
        self.book = None  # açılış kitabı (Book) — arka planda yüklenir
        self._book_name = ""
        self._book_move: str | None = None  # kitaptan gelen geçerli hamle
        self._book_fen: str | None = None

        self.overlay = OverlayWindow()
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.panel = Panel()
        self.panel.set_config(self.cfg)

        self.bridge = _Bridge()
        self.bridge.scan_result.connect(self._on_scan_result)
        self.bridge.status.connect(self._on_status)
        self.bridge.board_lost.connect(self._on_board_lost)
        self.bridge.analysis_ready.connect(self._on_analysis_ready)
        self.bridge.hide_for_capture.connect(self._on_hide_for_capture)
        self.bridge.restore_after_capture.connect(self._on_restore_after_capture)
        self.bridge.auto_play_failed.connect(self._on_auto_play_failed)

        self.panel.scan_toggled.connect(self._on_scan_toggled)
        self.panel.orientation_toggled.connect(self._on_orientation_toggled)
        self.panel.overlay_toggled.connect(self._on_overlay_toggled)
        self.panel.always_on_top_toggled.connect(self._on_always_on_top_toggled)
        self.panel.opponent_move_toggled.connect(self._on_opponent_move_toggled)
        self.panel.auto_play_toggled.connect(self._on_auto_play_toggled)
        self.panel.config_changed.connect(self._apply_config)
        self.panel.closed.connect(self.shutdown)
        self.panel.installEventFilter(self)

        self.engine = EngineService(self.cfg.engine_path, self.cfg.engine_threads, self.cfg.hash_mb)
        self.engine.start()
        self.worker = ScanWorker(
            self.cfg,
            PieceLibrary(),
            emit_result=self.bridge.scan_result.emit,
            emit_status=self.bridge.status.emit,
            emit_board_lost=self.bridge.board_lost.emit,
            before_workspace=self._before_workspace,
            after_workspace=self._after_workspace,
            desktop_union=lambda: self._union,
        )

        self._refresh_union()
        app = QGuiApplication.instance()
        if app is not None:
            app.screenAdded.connect(self._hook_screen)
            app.screenRemoved.connect(lambda _s: self._refresh_union())
            for screen in app.screens():
                self._hook_screen(screen)

        self._load_book_async(self.cfg.book)

    # ---- Yaşam döngüsü ----------------------------------------------------

    def start(self) -> None:
        self.panel.show()
        self.panel.set_status("Taranıyor…", "ok")
        self.worker.start()
        # Panel penceresi KWin'e kaydolduktan sonra "her zaman üstte" uygula.
        if self.cfg.always_on_top:
            QTimer.singleShot(300, lambda: self._apply_always_on_top(True))

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt adı)
        if watched is self.panel and event.type() == QEvent.Type.Close:
            QTimer.singleShot(0, self.shutdown)
        return super().eventFilter(watched, event)

    @Slot()
    def shutdown(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            self.worker.stop()
        except Exception:
            pass
        try:
            self.engine.close()
        except Exception:
            pass
        try:
            self.worker.join(0.8)
        except Exception:
            pass
        try:
            self.autoplayer.close()
        except Exception:
            pass
        self.overlay.set_suppressed(False)
        self.overlay.close()
        self.panel.close()
        self.qapp.quit()

    # ---- Ekran / masaüstü geometrisi ---------------------------------------

    def _refresh_union(self) -> None:
        app = QGuiApplication.instance()
        if app is None:
            return
        union = QRect()
        for screen in app.screens():
            union = screen.geometry() if union.isNull() else union.united(screen.geometry())
        if not union.isNull():
            self._union = (float(union.x()), float(union.y()), float(union.width()), float(union.height()))

    def _hook_screen(self, screen) -> None:
        try:
            screen.geometryChanged.connect(lambda _g: self._refresh_union())
        except Exception:
            pass
        self._refresh_union()

    def _screen_for_rect(self, rect: tuple[float, float, float, float]):
        """Dikdörtgenin merkezini içeren ekranı, yoksa merkeze en yakın ekranı döndürür."""
        screens = self.qapp.screens()
        if not screens:
            return None
        cx = rect[0] + rect[2] / 2.0
        cy = rect[1] + rect[3] / 2.0
        best = None
        best_dist = None
        for screen in screens:
            g = screen.geometry()
            if g.x() <= cx <= g.x() + g.width() and g.y() <= cy <= g.y() + g.height():
                return screen
            dx = max(g.x() - cx, 0.0, cx - (g.x() + g.width()))
            dy = max(g.y() - cy, 0.0, cy - (g.y() + g.height()))
            dist = dx * dx + dy * dy
            if best_dist is None or dist < best_dist:
                best, best_dist = screen, dist
        return best or self.qapp.primaryScreen()

    # ---- Tüm ekran yakalaması için overlay boşaltma (tarayıcı iş parçacığından çağrılır) ----

    def _before_workspace(self) -> None:
        self.bridge.hide_done.clear()
        try:
            self.bridge.hide_for_capture.emit()
        except RuntimeError:
            return
        self.bridge.hide_done.wait(0.5)

    def _after_workspace(self) -> None:
        try:
            self.bridge.restore_after_capture.emit()
        except RuntimeError:
            pass

    @Slot()
    def _on_hide_for_capture(self) -> None:
        if self._closing:
            return
        if not self.overlay.isVisible():
            self.bridge.hide_done.set()
            return
        self.overlay.set_suppressed(True)
        QTimer.singleShot(70, self.bridge.hide_done.set)

    @Slot()
    def _on_restore_after_capture(self) -> None:
        if self._closing:
            return
        self.overlay.set_suppressed(False)

    # ---- Tarayıcı sinyalleri ----------------------------------------------

    @Slot(object)
    def _on_scan_result(self, payload: ScanPayload) -> None:
        if self._closing or not self.cfg.enabled:
            return
        if payload.read.orientation != self.cfg.orientation:
            return  # yön değişiminden önce kuyruğa girmiş eski sonuç
        self.last_payload = payload
        update = payload.update
        self.panel.set_scan_result(payload)
        self.panel.set_status(f"Taranıyor • {'pencere' if payload.source == 'window' else 'tüm ekran'}", "ok")
        if update.fen != self.current_fen:
            self.current_fen = update.fen
            self._maybe_place_panel(payload)
            self._request_analysis(update.fen)
        if self.analysis is not None and self.analysis.fen == self.current_fen:
            self.panel.set_analysis(self.analysis, self._game_text)
        self._refresh_overlay()
        self._maybe_auto_play()

    @Slot(str, str)
    def _on_status(self, text: str, kind: str) -> None:
        if self._closing or not self.cfg.enabled:
            return
        self.panel.set_status(text, kind)

    @Slot(str)
    def _on_board_lost(self, reason: str) -> None:
        if self._closing:
            return
        self._clear_board(reason, status=("Tahta yok", "warn"))

    def _clear_board(self, reason: str, status: tuple[str, str] | None = None) -> None:
        self.last_payload = None
        self.current_fen = None
        self.analysis = None
        self._game_text = None
        self._req_seq = None
        self._clear_book_move()
        self.engine.cancel()
        self.panel.set_board_lost(reason)
        if self.cfg.enabled and status is not None:
            self.panel.set_status(*status)
        self.overlay.clear()
        self.overlay.hide()

    # ---- Motor -------------------------------------------------------------

    def _engine_callback(self, update: Analysis) -> None:
        try:
            self.bridge.analysis_ready.emit(update)
        except RuntimeError:
            pass

    def _request_analysis(self, fen: str) -> None:
        self._game_text = game_result_text(fen)
        cfg = self.cfg
        if self._game_text is not None:
            # Oyun bitti: motora sormaya gerek yok.
            self._req_seq = None
            self.engine.cancel()
            self._clear_book_move()
            self.analysis = Analysis(fen=fen, seq=-1, lines=(), depth=0, final=True)
            self.panel.set_analysis(self.analysis, self._game_text)
            return
        # Önce açılış kitabı: kitapta varsa motora sormadan oynanır.
        book_move = self._book_move_for(fen)
        if book_move is not None:
            self._req_seq = None
            self.engine.cancel()
            self.analysis = None
            self._book_move = book_move
            self._book_fen = fen
            self.panel.set_book_pending(book_move)
            return
        self._clear_book_move()
        self.analysis = None
        self.panel.set_analysis_pending()
        self._req_seq = self.engine.submit(
            fen,
            cfg.depth,
            cfg.movetime_ms,
            cfg.multipv,
            callback=self._engine_callback,
        )

    def _clear_book_move(self) -> None:
        self._book_move = None
        self._book_fen = None

    @Slot(object)
    def _on_analysis_ready(self, update: Analysis) -> None:
        if self._closing or self._req_seq is None or update.seq != self._req_seq:
            return
        if update.fen != self.current_fen:
            return
        self.analysis = update
        self.panel.set_analysis(update, self._game_text)
        if update.error:
            self.panel.set_status("Motor hatası", "error")
        self._refresh_overlay()
        self._maybe_auto_play()

    # ---- Ayar değişiklikleri -------------------------------------------------

    @Slot(bool)
    def _on_scan_toggled(self, enabled: bool) -> None:
        cfg = self.cfg.copy()
        cfg.enabled = enabled
        self._apply_config(cfg)

    @Slot()
    def _on_orientation_toggled(self) -> None:
        cfg = self.cfg.copy()
        cfg.orientation = "black" if cfg.orientation == "white" else "white"
        self._apply_config(cfg)

    @Slot(bool)
    def _on_overlay_toggled(self, enabled: bool) -> None:
        cfg = self.cfg.copy()
        cfg.overlay_enabled = enabled
        self._apply_config(cfg)

    @Slot(bool)
    def _on_always_on_top_toggled(self, enabled: bool) -> None:
        cfg = self.cfg.copy()
        cfg.always_on_top = enabled
        self._apply_config(cfg)

    @Slot(bool)
    def _on_opponent_move_toggled(self, enabled: bool) -> None:
        cfg = self.cfg.copy()
        cfg.show_opponent_move = enabled
        self._apply_config(cfg)

    # ---- Otomatik oynatma -------------------------------------------------

    def _user_turn(self) -> str:
        """Kullanıcının rengi tahta yönüdür (alttaki taraf)."""
        return "w" if self.cfg.orientation == "white" else "b"

    @Slot(bool)
    def _on_auto_play_toggled(self, enabled: bool) -> None:
        if enabled:
            ux, uy, uw, uh = self._union
            if uw <= 0 or uh <= 0:
                uw, uh = 1920.0, 1080.0
            try:
                self.autoplayer.ensure_open((ux, uy), (uw, uh))
            except PointerError as exc:
                self.panel.set_status(f"Otomatik oyna açılamadı: {exc}", "error")
                return
            self.panel.set_status("Otomatik oyna açık", "ok")
        else:
            self.autoplayer.close()
        cfg = self.cfg.copy()
        cfg.auto_play = enabled
        self._apply_config(cfg)
        # Kitap/motor kararını yeni ayara göre tazele.
        if self.cfg.enabled and self.current_fen is not None and self._game_text is None:
            self._request_analysis(self.current_fen)
        if enabled:
            self._maybe_auto_play()

    def _maybe_auto_play(self) -> None:
        """Koşullar uygunsa bir hamle oynatır: önce açılış kitabı, yoksa motor."""
        if self._closing or self._auto_playing or not self.cfg.auto_play or not self.cfg.enabled:
            return
        if self._game_text is not None:
            return
        payload = self.last_payload
        if payload is None or self.current_fen is None:
            return
        if payload.update.turn != self._user_turn():
            return
        if self.current_fen == self._auto_played_fen:
            return
        now = time.monotonic()
        if now - self._auto_play_time < 1.0:
            return
        # 1) Açılış kitabı (varsa) — motora sormadan hemen oynanır. Daha önce
        #    hesaplanan hamle (overlay okuyla aynı) yeniden kullanılır.
        uci = self._book_move if (self._book_move is not None and self._book_fen == self.current_fen) else None
        if uci is None:
            book_move = self._book_move_for(self.current_fen)
            if book_move is not None:
                self._book_move = book_move
                self._book_fen = self.current_fen
                uci = book_move
        # 2) Kitapta yoksa motorun nihai en iyi hamlesi.
        if uci is None:
            analysis = self.analysis
            if analysis is None or not analysis.final or not analysis.lines or analysis.fen != self.current_fen:
                return
            uci = analysis.lines[0].first_uci
        if len(uci) < 4:
            return
        self._auto_played_fen = self.current_fen
        self._auto_play_time = now
        if len(uci) > 4:
            self.panel.set_status("Otomatik oyna: terfi hamlesi desteklenmiyor", "warn")
            return
        self._auto_playing = True
        self.panel.set_status(f"Otomatik oynanıyor: {uci}", "ok")
        threading.Thread(
            target=self._run_auto_play,
            args=(
                payload.desktop_rect,
                self.cfg.orientation,
                uci,
                self.cfg.auto_play_input,
                self.cfg.auto_play_delay_ms,
            ),
            name="aychess-autoplay",
            daemon=True,
        ).start()

    def _run_auto_play(
        self, rect: tuple[float, float, float, float], orientation: str, uci: str, mode: str, delay_ms: int
    ) -> None:
        try:
            # Ayarlanabilir gecikme: daha hızlı/yavaş oynamak için.
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            if self._closing:
                return
            self.autoplayer.play_move(rect, orientation, uci, mode)
        except Exception as exc:  # PointerError ve beklenmeyen hatalar
            try:
                self.bridge.auto_play_failed.emit(str(exc))
            except RuntimeError:
                pass
        finally:
            self._auto_playing = False

    # ---- Açılış kitabı ----------------------------------------------------

    def _load_book_async(self, name: str) -> None:
        """Kitabı arka planda yükler (büyük kitaplar UI'ı bloklamasın)."""
        self.book = None
        self._book_name = name
        if not name:
            return

        def worker() -> None:
            try:
                book = load_book(name)
            except Exception:
                book = None
            if self._closing or self._book_name != name:
                return
            self.book = book

        threading.Thread(target=worker, name="aychess-book", daemon=True).start()

    def _book_move_for(self, fen: str) -> str | None:
        """Otomatik oyna açıkken ve sıra kullanıcıda ise kitabın önerdiği hamle."""
        if not (self.cfg.auto_play and self.cfg.enabled) or self.book is None:
            return None
        parts = fen.split()
        if len(parts) < 2 or parts[1] != self._user_turn():
            return None
        try:
            return self.book.move_for(fen)
        except Exception:
            return None

    @Slot(str)
    def _on_auto_play_failed(self, message: str) -> None:
        if self._closing:
            return
        self.panel.set_status(f"Otomatik oyna başarısız: {message}", "error")
        self.autoplayer.close()
        cfg = self.cfg.copy()
        cfg.auto_play = False
        self._apply_config(cfg)

    def _apply_always_on_top(self, enabled: bool | None = None) -> None:
        """Panel ve overlay pencerelerini diğer uygulamaların üzerinde tutar.

        Wayland'da pencere yığın sırası kompozitöre ait olduğundan KWin'in
        ``windowstate`` (ABOVE) özelliği kullanılır; başka bir pencere (örn.
        Firefox) odaklansa bile aychess pencereleri üstte kalır.
        """
        if self._closing:
            return
        value = self.cfg.always_on_top if enabled is None else bool(enabled)
        if not wininfo.kdotool_available():
            # kdotool yoksa Qt bayrağına geri düş (pencereyi yeniden göstermek gerekir).
            self._set_panel_on_top_qt(value)
            return
        # Hem panel hem de overlay (oklar) diğer uygulamaların üzerinde tutulur.
        for title in ("aychess Paneli", "aychess overlay"):
            window_id = wininfo.panel_window_id(title)
            if window_id is not None:
                wininfo.set_always_on_top(window_id, value)

    def _set_panel_on_top_qt(self, enabled: bool) -> None:
        current = bool(self.panel.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        if current == enabled:
            return
        self.panel.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
        if self.panel.isVisible():
            self.panel.show()

    @Slot(object)
    def _apply_config(self, new_cfg: Config) -> None:
        if self._closing:
            return
        new_cfg = new_cfg.normalized()
        old = self.cfg
        self.cfg = new_cfg
        self.panel.set_config(new_cfg)
        self._apply_always_on_top(new_cfg.always_on_top)
        try:
            save_config(new_cfg)
        except OSError as exc:
            self.panel.set_status(f"Ayar kaydedilemedi: {exc}", "error")
        self.worker.config = new_cfg

        if old.book != new_cfg.book:
            self._load_book_async(new_cfg.book)
            self._clear_book_move()
            if new_cfg.enabled and self.current_fen is not None and self._game_text is None:
                self._request_analysis(self.current_fen)

        engine_restart = (
            old.engine_path != new_cfg.engine_path
            or old.engine_threads != new_cfg.engine_threads
            or old.hash_mb != new_cfg.hash_mb
        )
        analysis_changed = (
            old.depth != new_cfg.depth
            or old.movetime_ms != new_cfg.movetime_ms
            or old.multipv != new_cfg.multipv
        )
        if engine_restart:
            self.engine.close()
            self.engine = EngineService(new_cfg.engine_path, new_cfg.engine_threads, new_cfg.hash_mb)
            self.engine.start()

        if old.orientation != new_cfg.orientation:
            self._clear_board("Tahta yönü değişti, taranıyor…")
            if new_cfg.enabled:
                self.panel.set_status("Taranıyor…", "ok")

        reanalyze = engine_restart or analysis_changed
        if not new_cfg.enabled:
            if old.enabled:
                self.engine.cancel()
                # Yarıda kalan analiz duraklatıldı; devam ederken yeniden istenir.
                if self.analysis is not None and not self.analysis.final:
                    self.analysis = None
                self.panel.set_status("Duraklatıldı", "warn")
        elif not old.enabled:
            self.panel.set_status("Taranıyor…", "ok")
            # Duraklatıldıktan sonra devam: mevcut pozisyonun analizini tazele.
            if self.current_fen is not None and self._game_text is None:
                self._request_analysis(self.current_fen)
        elif self.current_fen is not None and reanalyze:
            self._request_analysis(self.current_fen)

        self._refresh_overlay()

    # ---- Overlay -------------------------------------------------------------

    def _refresh_overlay(self) -> None:
        if self._closing:
            return
        payload = self.last_payload
        visible = (
            self.cfg.enabled
            and self.cfg.overlay_enabled
            and payload is not None
            and self.current_fen is not None
            and payload.update.fen == self.current_fen
        )
        if not visible:
            if self.overlay.isVisible():
                self.overlay.hide()
            return

        analysis = self.analysis if self.analysis is not None and self.analysis.fen == self.current_fen else None
        book_active = self._book_move is not None and self._book_fen == self.current_fen
        if analysis is not None:
            lines = analysis.lines
        elif book_active:
            # Kitap hamlesini de ok olarak göster.
            lines = (Line(rank=1, score_cp=None, mate=None, depth=0, uci_pv=(self._book_move,), san_pv=()),)
        else:
            lines = ()
        # Rakip sırasındayken (ve ayar kapalıyken) okları gizle; rozetler kalır.
        if hide_opponent_lines(self.cfg, payload.update.turn):
            lines = ()
        if self._game_text:
            eval_text: str | None = _short_result(self._game_text)
        elif analysis is not None and analysis.error:
            eval_text = "Hata"
        elif analysis is not None and analysis.lines:
            eval_text = f"{analysis.lines[0].score_text} · d{analysis.depth}"
        elif book_active:
            eval_text = "Kitap"
        else:
            eval_text = "düşünüyor…"

        self.overlay.set_state(
            board_rect=payload.desktop_rect,
            orientation=self.cfg.orientation,
            turn=payload.update.turn,
            lines=lines,
            eval_text=eval_text,
            show_turn=self.cfg.show_turn,
            show_eval=self.cfg.show_eval,
        )
        screen = self._screen_for_rect(payload.desktop_rect)
        if screen is None:
            return
        already = (
            self.overlay.isVisible()
            and self.overlay.screen is not None
            and self.overlay.screen.name() == screen.name()
        )
        if already:
            return
        prev_active = wininfo.active_window() if wininfo.kdotool_available() else None
        self.overlay.show_on(screen)
        # Overlay penceresi yeni göründüğünde KWin'e kaydolması için kısa bir
        # gecikmeyle "her zaman üstte" durumunu tazele.
        if self.cfg.always_on_top:
            QTimer.singleShot(200, self._apply_always_on_top)
        # Overlay ilk açıldığında KWin odağı ona verebilir; kısa süre sonra
        # odağı gerçekten overlay'deyse önceki pencereye geri ver.
        QTimer.singleShot(220, lambda: self._restore_focus_after_overlay(prev_active))

    def _restore_focus_after_overlay(self, prev_active: str | None) -> None:
        if self._closing or prev_active is None or not self.overlay.isVisible():
            return
        overlay_id = wininfo.panel_window_id("aychess overlay")
        if overlay_id is None:
            return
        current = wininfo.active_window()
        if current is not None and current == overlay_id and current != prev_active:
            wininfo.activate_window(prev_active)

    def _maybe_place_panel(self, payload: ScanPayload) -> None:
        """Panel ilk kez tahta bulunduğunda tahtanın sağına taşınır (kdotool varsa)."""
        if self._panel_placed:
            return
        self._panel_placed = True
        if not wininfo.kdotool_available():
            return
        panel_id = wininfo.panel_window_id("aychess Paneli")
        if panel_id is None:
            return
        rect = payload.desktop_rect
        screen = self._screen_for_rect(rect)
        if screen is None:
            return
        g = screen.geometry()
        panel_w = 420
        x = int(rect[0] + rect[2] + 18)
        if x + panel_w > g.x() + g.width() - 6:
            x = int(g.x() + g.width() - panel_w - 6)
        y = int(max(g.y() + 6, rect[1]))
        if y + 420 > g.y() + g.height():
            y = int(g.y() + 6)
        wininfo.window_move(panel_id, x, y)


def main(argv: list[str] | None = None) -> int:
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("aychess")
    app.setApplicationDisplayName("aychess")
    app.setDesktopFileName("aychess")
    app.setQuitOnLastWindowClosed(False)
    cfg = load_config()
    controller = App(app, cfg)
    controller.start()
    return int(app.exec())

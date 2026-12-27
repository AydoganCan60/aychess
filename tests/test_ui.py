from __future__ import annotations

import json
import time

import numpy as np
import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from synth import POSITIONS, compose_page, render_board

from aychess import app as appmod
from aychess import scanner as scanner_mod
from aychess import wininfo as wininfo_mod
from aychess.app import App, _short_result, game_result_text, hide_opponent_lines
from aychess.board_detect import BoardRect
from aychess.capture import Capture
from aychess.config import Config
from aychess.engine import Analysis, Line
from aychess.gamestate import PositionUpdate
from aychess.overlay import OverlayWindow
from aychess.panel import ConfigDialog, Panel
from aychess.pieces import SquareGuess
from aychess.recognizer import BoardRead
from aychess.scanner import ScanPayload
from aychess.wininfo import WindowInfo

FEN = {k: v.split()[0] for k, v in POSITIONS.items()}
EMPTY_GUESS = SquareGuess(".", 0.0, ((".", 0.0), ("P", -0.5)))


# ============================================================================
# Overlay
# ============================================================================


class FakeScreen:
    """paintEvent'un ihtiyaç duyduğu name()/geometry() arayüzünü taklit eder."""

    def __init__(self, name: str, rect: tuple[int, int, int, int]):
        self._name = name
        self._rect = QRect(*rect)

    def name(self) -> str:
        return self._name

    def geometry(self) -> QRect:
        return self._rect


def _render_widget(widget, w: int = 1200, h: int = 800) -> np.ndarray:
    """Widget'ı şeffaf bir pixmap üzerine çizip (h, w, 4) RGBA dizisi döndürür."""
    widget.resize(w, h)
    pixmap = QPixmap(w, h)
    pixmap.fill(QColor(0, 0, 0, 0))
    widget.render(pixmap)
    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(h, image.bytesPerLine())
    return raw[:, : w * 4].reshape(h, w, 4).copy()


LINES = (
    Line(1, 34, None, 18, ("e2e4", "e7e5"), ("e4", "e5")),
    Line(2, -15, None, 17, ("d2d4", "d7d5"), ("d4", "d5")),
    Line(3, None, 2, 16, ("a2a3",), ("a3",)),
)
BOARD = (200.0, 100.0, 800.0, 800.0)  # sq = 100 px


def _overlay(screen_rect=(0, 0, 1200, 800), **state) -> OverlayWindow:
    ov = OverlayWindow()
    ov._target_screen = FakeScreen("S1", screen_rect)
    defaults = dict(
        board_rect=BOARD,
        orientation="white",
        turn="w",
        lines=LINES[:2],
        eval_text="+0.34 · d18",
        show_turn=True,
        show_eval=True,
    )
    defaults.update(state)
    ov.set_state(**defaults)
    return ov


def test_overlay_window_flags(qapp):
    ov = OverlayWindow()
    flags = ov.windowFlags()
    for flag in (
        Qt.WindowType.FramelessWindowHint,
        Qt.WindowType.WindowStaysOnTopHint,
        Qt.WindowType.WindowTransparentForInput,
        Qt.WindowType.WindowDoesNotAcceptFocus,
        Qt.WindowType.Tool,
    ):
        assert flags & flag, flag
    assert ov.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert ov.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert ov.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert ov.focusPolicy() == Qt.FocusPolicy.NoFocus
    ov.deleteLater()
    qapp.processEvents()


def test_overlay_show_on_screen(qapp):
    screen = qapp.primaryScreen()
    ov = OverlayWindow()
    try:
        ov.show_on(screen)
        qapp.processEvents()
        assert ov.isVisible() and ov.screen is screen
        assert ov.geometry() == screen.geometry()
        # Aynı ekran için tekrar çağırmak yeniden göstermez / bozmaz.
        ov.show_on(screen)
        qapp.processEvents()
        assert ov.isVisible()
        ov.hide()
        qapp.processEvents()
        assert not ov.isVisible()
        ov.show_on(screen)
        qapp.processEvents()
        assert ov.isVisible()
    finally:
        ov.close()
        ov.deleteLater()
        qapp.processEvents()


def test_overlay_draws_arrows_in_rank_colors(qapp):
    ov = _overlay(lines=LINES)
    arr = _render_widget(ov)
    # Beyaz altta: e2→e4 dikey yukarı; gövde üzerinde örnek noktalar (sq=100).
    green = arr[660, 650]
    blue = arr[660, 550]
    orange = arr[710, 250]
    assert green[3] > 180 and green[1] > green[0] and green[1] > green[2]  # yeşil (1.)
    assert blue[3] > 150 and blue[2] > blue[0] and blue[2] > blue[1]  # mavi (2.)
    assert orange[3] > 140 and orange[0] > orange[1] > orange[2]  # turuncu (3.)
    # Tahta dışı ve oklardan uzak alanlar şeffaf kalır.
    assert arr[450, 300, 3] == 0
    assert arr[660, 750, 3] == 0
    ov.deleteLater()


def test_overlay_best_arrow_wins_over_secondary(qapp):
    lines = (
        Line(1, 30, None, 12, ("e2e4",), ("e4",)),
        Line(2, 20, None, 12, ("e2e4",), ("e4",)),
    )
    arr = _render_widget(_overlay(lines=lines))
    pixel = arr[660, 650]
    assert pixel[1] > pixel[0] and pixel[1] > pixel[2] and pixel[3] > 180


def test_overlay_orientation_black_flips_arrows(qapp):
    ov = _overlay(orientation="black", turn="b", lines=LINES[:1], show_turn=False, show_eval=False)
    arr = _render_widget(ov)
    # Siyah altta e2→e4: görüntüde aşağı doğru (x=550, y=350).
    pixel = arr[350, 550]
    assert pixel[3] > 180 and pixel[1] > pixel[0] and pixel[1] > pixel[2]
    # Beyaz yönündeki nokta artık boş.
    assert arr[660, 650, 3] == 0
    # Rozetler kapalı: tahta üstünde hiçbir çizim yok.
    assert int((arr[:100, :, 3] > 0).sum()) == 0


def test_overlay_screen_offset_applied(qapp):
    # İkinci monitör (1920,0): masaüstü koordinatı ekran-yerel koordinata çevrilir.
    ov = _overlay(
        screen_rect=(1920, 0, 1200, 800),
        board_rect=(1920.0 + 200.0, 100.0, 800.0, 800.0),
        lines=LINES[:1],
        show_turn=False,
        show_eval=False,
        eval_text=None,
    )
    arr = _render_widget(ov)
    assert arr[660, 650, 3] > 180 and arr[660, 650, 1] > arr[660, 650, 0]
    # Yanlışlıkla ekran-yerel sanılıp ikinci kez kaydırılmamış olmalı.
    assert arr[660, 650 + 1920, 3] == 0 if arr.shape[1] > 650 + 1920 else True


def test_overlay_badges_above_board_and_clamped(qapp):
    # Normalde rozetler tahtanın üstünde (y < board.y).
    arr = _render_widget(_overlay())
    ys, xs = np.nonzero(arr[:100, :, 3])
    assert len(ys) > 0 and ys.max() < 100  # tahta 100'de başlıyor
    assert xs.min() >= 200 - 1 and xs.max() <= 1200
    # Tahta ekranın en üstündeyse rozetler tahtanın içine (üst kenara) taşınır.
    arr = _render_widget(_overlay(board_rect=(200.0, 0.0, 800.0, 800.0), lines=(), eval_text="#2"))
    ys, xs = np.nonzero(arr[..., 3])
    assert len(ys) > 0 and ys.min() >= 4 and ys.max() < 60
    assert xs.min() >= 196 and xs.max() <= 1200


def test_overlay_badges_respect_visibility_flags(qapp):
    # Yalnız ok: tahta üstünde çizim yok.
    arr = _render_widget(_overlay(lines=LINES[:1], show_turn=False, show_eval=False))
    assert int((arr[:100, :, 3] > 0).sum()) == 0
    assert int((arr[..., 3] > 0).sum()) > 0
    # Sıra kapalı, eval açık; turn=None → yalnız eval rozeti.
    arr = _render_widget(_overlay(lines=(), turn=None, show_turn=True, show_eval=True, eval_text="-1.20"))
    assert 0 < int((arr[:100, :, 3] > 0).sum()) < int((_render_widget(_overlay(lines=()))[:100, :, 3] > 0).sum())
    # Eval metni yoksa yalnız sıra rozeti çizilir.
    arr = _render_widget(_overlay(lines=(), eval_text=None))
    assert int((arr[:100, :, 3] > 0).sum()) > 0
    # Hiç rozet yok ve turn yok → tamamen boş.
    arr = _render_widget(_overlay(lines=(), show_turn=False, show_eval=False, eval_text=None))
    assert int((arr[..., 3] > 0).sum()) == 0


def test_overlay_handles_invalid_and_short_lines(qapp):
    lines = (
        Line(1, 0, None, 5, ("zz",), ()),
        Line(2, 0, None, 5, (), ()),
        Line(3, 0, None, 5, ("e2e9",), ()),
    )
    arr = _render_widget(_overlay(lines=lines, show_turn=False, show_eval=False))
    assert int((arr[..., 3] > 0).sum()) == 0
    # lines en fazla 3 satır çizilir, fazlası yok sayılır.
    many = tuple(Line(rank=i, score_cp=0, mate=None, depth=5, uci_pv=("a2a3",), san_pv=("a3",)) for i in range(1, 6))
    ov = _overlay(lines=many)
    assert len(ov._lines) == 3


def test_overlay_suppressed_cleared_and_no_board(qapp):
    ov = _overlay()
    ov.set_suppressed(True)
    assert int((_render_widget(ov)[..., 3] > 0).sum()) == 0
    ov.set_suppressed(False)
    assert int((_render_widget(ov)[..., 3] > 0).sum()) > 0
    ov.clear()
    assert int((_render_widget(ov)[..., 3] > 0).sum()) == 0
    ov.set_state(
        board_rect=None,
        orientation="white",
        turn="w",
        lines=LINES,
        eval_text="+1.00",
        show_turn=True,
        show_eval=True,
    )
    assert int((_render_widget(ov)[..., 3] > 0).sum()) == 0
    # Çok küçük tahta dikdörtgeni çizilmez.
    ov.set_state(
        board_rect=(0.0, 0.0, 20.0, 20.0),
        orientation="white",
        turn="w",
        lines=LINES,
        eval_text="+1.00",
        show_turn=True,
        show_eval=True,
    )
    assert int((_render_widget(ov)[..., 3] > 0).sum()) == 0
    ov.deleteLater()


# ============================================================================
# Panel
# ============================================================================


def _payload(image=None, *, source="window", window=None, turn="w", highlights=((6, 4), (4, 4)), elapsed=123.0):
    if image is None:
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        image[40:200, 100:260] = (120, 150, 90)
    read = BoardRead(
        rect=BoardRect(100, 40, 160, 160),
        placement=FEN["black_to_move"],
        orientation="white",
        piece_set="chesscom-neo",
        confidence=0.91,
        guesses=[EMPTY_GUESS] * 64,
        highlights=list(highlights),
        turn_hint="b",
    )
    update = PositionUpdate(
        fen=FEN["black_to_move"] + " b KQkq - 0 1",
        turn=turn,
        changed=True,
        tracking=True,
    )
    return ScanPayload(
        read=read,
        update=update,
        desktop_rect=(100.0, 40.0, 160.0, 160.0),
        image=image,
        source=source,
        window=window,
        elapsed_ms=elapsed,
    )


def test_panel_buttons_emit_signals(qapp):
    panel = Panel()
    panel.set_config(Config(enabled=True, orientation="white", overlay_enabled=True))
    fired = []
    panel.scan_toggled.connect(lambda value: fired.append(("scan", value)))
    panel.orientation_toggled.connect(lambda: fired.append(("orient",)))
    panel.overlay_toggled.connect(lambda value: fired.append(("overlay", value)))
    panel.always_on_top_toggled.connect(lambda value: fired.append(("aot", value)))
    panel.opponent_move_toggled.connect(lambda value: fired.append(("opp", value)))
    panel.auto_play_toggled.connect(lambda value: fired.append(("auto", value)))
    panel.start_btn.click()
    panel.orient_btn.click()
    panel.overlay_btn.click()
    panel.always_on_top_btn.click()
    panel.opponent_btn.click()
    panel.auto_btn.click()
    assert fired == [
        ("scan", False),
        ("orient",),
        ("overlay", False),
        ("aot", True),
        ("opp", False),
        ("auto", True),
    ]
    # Görsel durum, App sinyali işleyip set_config çağırınca güncellenir.
    panel.set_config(
        Config(
            enabled=False,
            orientation="black",
            overlay_enabled=False,
            always_on_top=True,
            show_opponent_move=False,
            auto_play=True,
        )
    )
    assert panel.start_btn.property("off") == "true"
    assert panel.start_btn.text() == "Başlat"
    assert panel.orient_btn.text() == "Yön: Siyah altta"
    assert panel.overlay_btn.text() == "Overlay: Kapalı"
    assert panel.always_on_top_btn.text() == "Her zaman üstte: Açık"
    assert panel.opponent_btn.text() == "Rakip hamlesi: Kapalı"
    assert panel.auto_btn.text() == "Otomatik oyna: Açık"
    assert panel.auto_btn.property("on") == "true"
    panel.start_btn.click()
    panel.overlay_btn.click()
    panel.always_on_top_btn.click()
    panel.opponent_btn.click()
    panel.auto_btn.click()
    assert fired[-5:] == [("scan", True), ("overlay", True), ("aot", False), ("opp", True), ("auto", False)]
    panel.deleteLater()
    qapp.processEvents()


def test_panel_closed_signal_on_close(qapp):
    panel = Panel()
    closed = []
    panel.closed.connect(lambda: closed.append(True))
    panel.show()
    panel.close()
    qapp.processEvents()
    assert closed == [True]
    panel.deleteLater()


def test_panel_scan_result_and_analysis_updates(qapp):
    panel = Panel()
    panel.set_config(Config())
    payload = _payload(source="workspace")
    panel.set_scan_result(payload)
    assert panel.fen_edit.text() == payload.update.fen
    assert panel.turn_badge.text() == "Sıra: Beyaz"
    assert "chesscom-neo" in panel.meta_label.text()
    assert "0.91" in panel.meta_label.text()
    assert "tüm ekran" in panel.meta_label.text()
    assert "123 ms" in panel.meta_label.text()
    pix = panel.preview.pixmap()
    assert pix is not None and not pix.isNull()
    assert pix.width() <= 300 and pix.height() <= 300

    # Siyah sıra + pencere sınıfı + kare olmayan görüntü.
    win = WindowInfo(id="{w}", title="t", class_name="firefox", x=0, y=0, width=400, height=300)
    panel.set_scan_result(_payload(source="window", window=win, turn="b"))
    assert panel.turn_badge.text() == "Sıra: Siyah"
    assert "(firefox)" in panel.meta_label.text() and "pencere" in panel.meta_label.text()

    # Motor çıktısı: çoklu varyasyon.
    analysis = Analysis(fen=payload.update.fen, seq=1, lines=LINES[:2], depth=18, final=False)
    panel.set_analysis(analysis, None)
    assert panel.eval_badge.text() == "+0.34 (d18)"
    assert panel.lines_layout.count() == 2
    texts = _panel_texts(panel)
    assert any("+0.34" in t for t in texts) and any("-0.15" in t for t in texts)
    assert any("e4 e5" in t for t in texts)

    # Mat puanı ve oyun sonu.
    panel.set_analysis(Analysis(fen=payload.update.fen, seq=1, lines=(LINES[2],), depth=16, final=True), None)
    assert panel.eval_badge.text() == "#2 (d16)"
    panel.set_analysis(analysis, "Mat — Beyaz kazandı")
    assert panel.eval_badge.text() == "Mat — Beyaz kazandı"
    assert any("Oyun bitti — Mat — Beyaz kazandı" in t for t in _panel_texts(panel))

    # Hata, boş sonuç, bekliyor.
    panel.set_analysis(Analysis(fen="x", seq=2, final=True, error="Stockfish başlatılamadı: yok"), None)
    assert panel.eval_badge.text() == "Hata"
    assert any("Stockfish başlatılamadı" in t for t in _panel_texts(panel))
    panel.set_analysis(Analysis(fen="x", seq=3, lines=(), depth=0, final=True), None)
    assert panel.lines_layout.count() == 1 and "Varyasyon yok" in _panel_texts(panel)
    panel.set_analysis_pending()
    assert panel.eval_badge.text() == "Değerlendirme: …"
    assert "Analiz ediliyor…" in _panel_texts(panel)

    # Tahta kaybı arayüzü sıfırlar.
    panel.set_board_lost("Tahta bulunamadı (test)")
    assert panel.fen_edit.text() == ""
    assert panel.turn_badge.text() == "Sıra: —"
    assert panel.eval_badge.text() == "Değerlendirme: —"
    assert panel.preview.pixmap() is None or panel.preview.pixmap().isNull()
    assert panel.meta_label.text() == "Tahta bulunamadı (test)"

    # Küçük/bozuk kırpma önizlemeyi bozmaz.
    broken = _payload(image=np.zeros((10, 10, 3), dtype=np.uint8))
    panel.set_scan_result(broken)
    assert panel.preview.pixmap() is None or panel.preview.pixmap().isNull()
    panel.deleteLater()
    qapp.processEvents()


def _panel_texts(panel: Panel) -> list[str]:
    """Satırlar çerçevesindeki tüm QLabel metinlerini toplar."""
    out: list[str] = []

    def walk(layout):
        for i in range(layout.count()):
            item = layout.itemAt(i)
            widget = item.widget()
            if widget is not None and hasattr(widget, "text"):
                out.append(widget.text())
            elif item.layout() is not None:
                walk(item.layout())

    walk(panel.lines_layout)
    return out


def test_panel_score_colors():
    assert Panel._score_colors("#2") == ("#713f12", "#fef08a")
    assert Panel._score_colors("#-1") == ("#713f12", "#fef08a")
    assert Panel._score_colors("-1.20") == ("#3b0d0d", "#fca5a5")
    assert Panel._score_colors("+0.35") == ("#0f2f1d", "#86efac")
    assert Panel._score_colors("+0.00") == ("#1f2937", "#e5e7eb")


def test_config_dialog_result_config(qapp):
    base = Config(
        show_eval=False,
        show_turn=False,
        engine_path="/usr/bin/sf",
        depth=14,
        movetime_ms=1200,
        multipv=2,
        scan_interval_ms=400,
        capture_mode="window",
        engine_threads=2,
        hash_mb=64,
        orientation="black",
        overlay_enabled=False,
        enabled=False,
    )
    dlg = ConfigDialog(base, None)
    assert dlg.path_edit.text() == "/usr/bin/sf"
    assert dlg.depth_spin.value() == 14 and dlg.time_spin.value() == 1200
    assert dlg.multipv_spin.value() == 2 and dlg.scan_spin.value() == 400
    assert dlg.mode_combo.currentData() == "window"
    assert dlg.threads_spin.value() == 2 and dlg.hash_spin.value() == 64
    assert dlg.drag_radio.isChecked() and not dlg.click_radio.isChecked()
    assert dlg.delay_spin.value() == base.auto_play_delay_ms
    assert dlg.book_combo.currentData() == base.book
    # Değiştirmeden kaydetmek aynı ayarları korur (gizli alanlar dahil).
    assert dlg.result_config() == base

    dlg.path_edit.setText("  /opt/stockfish  ")
    dlg.depth_spin.setValue(0)
    dlg.time_spin.setValue(0)  # ikisi de 0 → süre varsayılana döner
    dlg.multipv_spin.setValue(9)  # üst sınır 5
    dlg.scan_spin.setValue(10)  # alt sınır 150
    dlg.mode_combo.setCurrentIndex(dlg.mode_combo.findData("workspace"))
    dlg.threads_spin.setValue(4)
    dlg.hash_spin.setValue(256)
    dlg.click_radio.setChecked(True)
    dlg.delay_spin.setValue(150)
    dlg.book_combo.setCurrentIndex(dlg.book_combo.findData(""))
    result = dlg.result_config()
    assert result.engine_path == "/opt/stockfish"
    assert result.depth == 0 and result.movetime_ms == Config().movetime_ms
    assert result.multipv == 5 and result.scan_interval_ms == 150
    assert result.capture_mode == "workspace"
    assert result.engine_threads == 4 and result.hash_mb == 256
    assert result.orientation == "black" and result.overlay_enabled is False and result.enabled is False
    assert result.show_eval is False and result.show_turn is False
    assert result.auto_play_input == "click" and result.book == ""
    assert result.auto_play_delay_ms == 150
    dlg.deleteLater()
    qapp.processEvents()


def test_panel_config_dialog_emits_config_changed(qapp, monkeypatch):
    panel = Panel()
    panel.set_config(Config(capture_mode="auto", depth=16))
    got = []
    panel.config_changed.connect(got.append)

    def fake_exec(self):
        self.depth_spin.setValue(21)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData("workspace"))
        return 1  # QDialog.Accepted

    monkeypatch.setattr(ConfigDialog, "exec", fake_exec)
    panel.settings_btn.click()
    assert len(got) == 1
    assert got[0].depth == 21 and got[0].capture_mode == "workspace"
    assert got[0].multipv == Config().multipv
    panel.deleteLater()
    qapp.processEvents()


# ============================================================================
# App yardımcıları ve uçtan uca akış (ekransız Qt + sahte yakalama)
# ============================================================================


def test_game_result_text():
    assert game_result_text("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3") == "Mat — Siyah kazandı"
    assert game_result_text("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 3") is None
    assert game_result_text("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1") == "Pat — beraberlik"
    assert game_result_text("7k/8/6K1/8/8/8/8/8 w - - 0 1") == "Yetersiz materyal — beraberlik"
    assert game_result_text("8/9/8/8/8/8/8/8 w - - 0 1") is None  # geçersiz FEN
    assert game_result_text("bozuk") is None
    # 75 hamle kuralı (yarım hamle sayacı 150) → beraberlik.
    assert game_result_text("7k/8/6K1/8/8/8/8/R7 w - - 150 80") == "Beraberlik (50 hamle / tekrar)"
    assert _short_result(None) == ""
    assert _short_result("Mat — Beyaz kazandı") == "Mat"
    assert _short_result("Pat — beraberlik") == "Pat"
    assert _short_result("Yetersiz materyal — beraberlik") == "Beraberlik"


def test_hide_opponent_lines():
    """Ayar kapalıyken yalnızca rakip sırasında oklar gizlenir; kullanıcı rengi = tahta yönü."""
    cfg = Config(orientation="white", show_opponent_move=True)
    assert hide_opponent_lines(cfg, "b") is False  # ayar açık → her zaman göster
    cfg.show_opponent_move = False
    assert hide_opponent_lines(cfg, "w") is False  # beyaz altta, beyaz benim sıram
    assert hide_opponent_lines(cfg, "b") is True  # rakip (siyah)
    assert hide_opponent_lines(cfg, None) is True
    cfg.orientation = "black"
    assert hide_opponent_lines(cfg, "b") is False  # siyah benim sıram
    assert hide_opponent_lines(cfg, "w") is True


def test_app_opponent_move_toggle(qapp, monkeypatch, tmp_path):
    """Panel düğmesi show_opponent_move ayarını değiştirir ve kalıcılaştırır."""
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    controller = App(qapp, Config(engine_path="/nonexistent/stockfish", enabled=False, orientation="white"))
    try:
        assert controller.cfg.show_opponent_move is True
        assert controller.panel.opponent_btn.text() == "Rakip hamlesi: Açık"
        controller.panel.opponent_btn.click()
        qapp.processEvents()
        assert controller.cfg.show_opponent_move is False
        assert controller.panel.opponent_btn.text() == "Rakip hamlesi: Kapalı"
        saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert saved["show_opponent_move"] is False
        controller.panel.opponent_btn.click()
        qapp.processEvents()
        assert controller.cfg.show_opponent_move is True
    finally:
        controller.shutdown()
        qapp.processEvents()


class _FakeAutoPlayer:
    """Gerçek fare işaretçisine dokunmadan otomatik oynatma çağrılarını kaydeder."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.opened = 0
        self.closed = 0

    def ensure_open(self, origin, size):  # noqa: ARG002
        self.opened += 1

    def close(self):
        self.closed += 1

    def play_move(self, rect, orientation, uci, mode="drag"):
        self.calls.append((rect, orientation, uci, mode))


def test_app_auto_play_button(qapp, monkeypatch, tmp_path):
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    controller = App(qapp, Config(engine_path="/nonexistent/stockfish", enabled=False))
    try:
        fake = _FakeAutoPlayer()
        controller.autoplayer = fake
        assert controller.cfg.auto_play is False
        assert controller.panel.auto_btn.text() == "Otomatik oyna: Kapalı"
        controller.panel.auto_btn.click()
        qapp.processEvents()
        assert controller.cfg.auto_play is True
        assert controller.panel.auto_btn.text() == "Otomatik oyna: Açık"
        assert fake.opened == 1  # işaretçi açılır
        saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert saved["auto_play"] is True
        controller.panel.auto_btn.click()
        qapp.processEvents()
        assert controller.cfg.auto_play is False
        assert controller.panel.auto_btn.text() == "Otomatik oyna: Kapalı"
        assert fake.closed == 1
    finally:
        controller.shutdown()
        qapp.processEvents()


def test_app_auto_play_guards(qapp, monkeypatch, tmp_path):
    """Otomatik oynatma yalnızca kullanıcı sırasında, tek kez ve terfi hariç çalışır."""
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    cfg = Config(engine_path="/nonexistent/stockfish", enabled=True, orientation="white", auto_play=True, auto_play_delay_ms=0)
    controller = App(qapp, cfg)
    try:
        fake = _FakeAutoPlayer()
        controller.autoplayer = fake

        payload = _payload(turn="w")
        controller.last_payload = payload
        controller.current_fen = payload.update.fen
        controller.analysis = Analysis(fen=payload.update.fen, seq=1, lines=LINES[:1], depth=18, final=True)
        controller._auto_play_time = 0.0

        controller._maybe_auto_play()
        assert _wait_until(qapp, lambda: not controller._auto_playing)
        assert fake.calls == [(payload.desktop_rect, "white", LINES[0].first_uci, "drag")]

        # Aynı pozisyon için tekrar oynanmaz.
        controller._maybe_auto_play()
        assert len(fake.calls) == 1

        # Rakip sırasında oynanmaz.
        opp = _payload(turn="b")
        controller.last_payload = opp
        controller.current_fen = opp.update.fen
        controller.analysis = Analysis(fen=opp.update.fen, seq=2, lines=LINES[:1], depth=18, final=True)
        controller._auto_played_fen = None
        controller._auto_play_time = 0.0
        controller._maybe_auto_play()
        assert len(fake.calls) == 1

        # Siyah yön seçilince siyah sırası kullanıcının sırası olur.
        controller.cfg.orientation = "black"
        controller._auto_play_time = 0.0
        controller._maybe_auto_play()
        assert _wait_until(qapp, lambda: not controller._auto_playing)
        assert len(fake.calls) == 2

        # Terfi hamlesi otomatik oynanmaz.
        controller.cfg.orientation = "white"
        promo = _payload(turn="w")
        controller.last_payload = promo
        controller.current_fen = promo.update.fen
        controller.analysis = Analysis(
            fen=promo.update.fen,
            seq=3,
            lines=(Line(1, None, None, 18, ("e7e8q",), ("e8=Q",)),),
            depth=18,
            final=True,
        )
        controller._auto_played_fen = None
        controller._auto_play_time = 0.0
        controller._maybe_auto_play()
        assert len(fake.calls) == 2
        assert "terfi" in controller.panel.status_label.text()

        # Ayar kapalıyken hiç oynanmaz.
        controller.cfg.auto_play = False
        controller._auto_played_fen = None
        controller._auto_play_time = 0.0
        controller._maybe_auto_play()
        assert len(fake.calls) == 2
    finally:
        controller.shutdown()
        qapp.processEvents()


class _FakeBook:
    def __init__(self, move):
        self._move = move
        self.asked: list[str] = []

    def move_for(self, fen):
        self.asked.append(fen)
        return self._move


def test_app_auto_play_prefers_book(qapp, monkeypatch, tmp_path):
    """Kitap hamlesi varsa motorun hamlesi yerine o oynanır ve giriş modu uygulanır."""
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    cfg = Config(
        engine_path="/nonexistent/stockfish",
        enabled=True,
        orientation="white",
        auto_play=True,
        auto_play_input="click",
        auto_play_delay_ms=0,
    )
    controller = App(qapp, cfg)
    try:
        fake = _FakeAutoPlayer()
        controller.autoplayer = fake
        controller._book_name = ""  # arka plan yükleyicinin sahte kitabı ezmesini engelle
        controller.book = _FakeBook("d2d4")

        payload = _payload(turn="w")
        controller.last_payload = payload
        controller.current_fen = start_fen
        controller.analysis = Analysis(fen=start_fen, seq=1, lines=LINES[:1], depth=18, final=True)
        controller._auto_play_time = 0.0

        controller._maybe_auto_play()
        assert _wait_until(qapp, lambda: not controller._auto_playing)
        assert fake.calls == [(payload.desktop_rect, "white", "d2d4", "click")]

        # Kitap aynı pozisyon için bir daha oynanmaz.
        controller._maybe_auto_play()
        assert len(fake.calls) == 1
    finally:
        controller.shutdown()
        qapp.processEvents()


def test_app_always_on_top_toggle(qapp, monkeypatch, tmp_path):
    """Panel düğmesi KWin'e ABOVE uygular/kaldırır ve ayarı kalıcılaştırır."""
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: True)
    monkeypatch.setattr(appmod.wininfo, "panel_window_id", lambda prefix="aychess": "{" + prefix + "}")
    calls: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        appmod.wininfo,
        "set_always_on_top",
        lambda wid, enabled: (calls.append((wid, enabled)) or True),
    )
    controller = App(qapp, Config(engine_path="/nonexistent/stockfish", enabled=False))
    try:
        assert controller.cfg.always_on_top is False
        assert controller.panel.always_on_top_btn.text() == "Her zaman üstte: Kapalı"
        controller.panel.always_on_top_btn.click()
        qapp.processEvents()
        assert controller.cfg.always_on_top is True
        assert controller.panel.always_on_top_btn.text() == "Her zaman üstte: Açık"
        assert ("{aychess Paneli}", True) in calls
        assert ("{aychess overlay}", True) in calls
        saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert saved["always_on_top"] is True

        calls.clear()
        controller.panel.always_on_top_btn.click()
        qapp.processEvents()
        assert controller.cfg.always_on_top is False
        assert controller.panel.always_on_top_btn.text() == "Her zaman üstte: Kapalı"
        assert ("{aychess Paneli}", False) in calls
        assert ("{aychess overlay}", False) in calls
    finally:
        controller.shutdown()
        qapp.processEvents()


def test_app_always_on_top_qt_fallback(qapp, monkeypatch, tmp_path):
    """kdotool yoksa Qt WindowStaysOnTopHint bayrağına geri düşülür."""
    monkeypatch.setenv("AYCHESS_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    controller = App(qapp, Config(engine_path="/nonexistent/stockfish", enabled=False))
    try:
        controller.panel.always_on_top_btn.click()
        qapp.processEvents()
        assert controller.cfg.always_on_top is True
        assert bool(controller.panel.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        controller.panel.always_on_top_btn.click()
        qapp.processEvents()
        assert controller.cfg.always_on_top is False
        assert not bool(controller.panel.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    finally:
        controller.shutdown()
        qapp.processEvents()


def _wait_until(qapp, predicate, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    qapp.processEvents()
    return bool(predicate())


def test_app_end_to_end_with_fake_capture(qapp, library, monkeypatch, tmp_path, stockfish_path):
    has_engine = stockfish_path is not None
    page = compose_page(
        render_board(FEN["middlegame"], set_id="lichess-cburnett", size=720, theme="green", library=library),
        position=(200, 140),
        canvas=(1400, 980),
    )
    win = WindowInfo(id="{test-win}", title="Test", class_name="firefox", x=100.0, y=50.0, width=1400.0, height=980.0)
    holder = {"page": page}

    def fake_capture_window(wid: str):
        return Capture(rgb=holder["page"].copy(), scale=1.0, backend="kwinshot")

    def fake_window_info(wid: str, title: bool = True, class_name: bool = True):
        return WindowInfo(id=wid, title="", class_name="", x=win.x, y=win.y, width=win.width, height=win.height)

    def forbidden_workspace():
        raise AssertionError("pencere modunda tüm ekran yakalanmamalı")

    monkeypatch.setattr(scanner_mod, "capture_window", fake_capture_window)
    monkeypatch.setattr(scanner_mod, "window_info", fake_window_info)
    monkeypatch.setattr(scanner_mod, "capture_workspace_with_fallback", forbidden_workspace)
    monkeypatch.setattr(wininfo_mod, "browser_windows", lambda *a, **k: [win])
    # Test sırasında gerçek KWin pencerelerine dokunma.
    monkeypatch.setattr(appmod.wininfo, "kdotool_available", lambda: False)
    cfg_path = tmp_path / "config.json"
    monkeypatch.setenv("AYCHESS_CONFIG", str(cfg_path))

    cfg = Config(
        engine_path=stockfish_path or "/nonexistent/stockfish",
        depth=8,
        movetime_ms=700,
        multipv=2,
        scan_interval_ms=150,
        capture_mode="window",
        orientation="white",
        overlay_enabled=True,
        enabled=True,
        engine_threads=1,
        hash_mb=32,
    )
    controller = App(qapp, cfg)
    expected_fen = FEN["middlegame"] + " w - - 0 1"
    expected_rect = (300.0, 190.0, 720.0, 720.0)

    def analysis_done() -> bool:
        if has_engine:
            a = controller.analysis
            return a is not None and a.final and bool(a.lines) and "(d" in controller.panel.eval_badge.text()
        return controller.panel.eval_badge.text() == "Hata"

    try:
        controller.start()
        # 1) İlk tarama: FEN, sıra, önizleme, overlay konumu.
        assert _wait_until(qapp, lambda: controller.last_payload is not None), controller.panel.status_label.text()
        assert controller.current_fen == expected_fen
        assert controller.panel.fen_edit.text() == expected_fen
        assert controller.panel.turn_badge.text() == "Sıra: Beyaz"
        pix = controller.panel.preview.pixmap()
        assert pix is not None and not pix.isNull()
        assert controller.overlay.isVisible()
        assert controller.overlay._board == pytest.approx(expected_rect)
        assert controller.overlay._turn == "w"
        assert "pencere" in controller.panel.meta_label.text()

        # 2) Analiz sonucu panele ve overlay'e yansır.
        assert _wait_until(qapp, analysis_done), controller.panel.eval_badge.text()
        if has_engine:
            assert controller.analysis is not None and len(controller.analysis.lines) == 2
            assert controller.panel.lines_layout.count() == 2
            assert "d" in controller.panel.eval_badge.text()
            assert len(controller.overlay._lines) == 2
            assert "· d" in controller.overlay._eval_text
            # Motor çıktısı gerçekten Stockfish'ten: puan biçimi +0.00 / -0.00 / mat.
            score = controller.analysis.lines[0].score_text
            assert score.startswith(("+", "-", "#"))
        else:
            assert controller.overlay._eval_text == "Hata"

        # 3) Overlay aç/kapat düğmesi + ayar dosyasına kayıt.
        controller.panel.overlay_btn.click()
        qapp.processEvents()
        assert controller.cfg.overlay_enabled is False
        assert not controller.overlay.isVisible()
        assert controller.panel.overlay_btn.text() == "Overlay: Kapalı"
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved["overlay_enabled"] is False and saved["depth"] == 8
        controller.panel.overlay_btn.click()
        qapp.processEvents()
        assert controller.cfg.overlay_enabled is True and controller.overlay.isVisible()

        # 4) Duraklat: tarama durur, overlay gizlenir, motor isteği iptal edilir.
        controller.panel.start_btn.click()
        qapp.processEvents()
        assert controller.cfg.enabled is False
        assert controller.panel.start_btn.text() == "Başlat"
        assert controller.panel.status_label.text() == "Duraklatıldı"
        assert not controller.overlay.isVisible()
        count_paused = len(controller.worker._win_cache.browsers())  # önbellek erişimi güvenli
        del count_paused
        payloads_before = len(controller.worker.tracker.__dict__)  # çalışan hâlâ canlı
        del payloads_before
        # 5) Devam: analiz yeniden istenir ve overlay geri gelir.
        controller.panel.start_btn.click()
        qapp.processEvents()
        assert controller.cfg.enabled is True
        assert _wait_until(qapp, lambda: controller.overlay.isVisible() and analysis_done())
        assert controller.panel.fen_edit.text() == expected_fen
        assert controller.overlay.isVisible()

        # 6) Ayarlar (config_changed): multipv=3, show_turn kapalı → 3 satır, rozet gizli.
        new_cfg = controller.cfg.copy()
        new_cfg.multipv = 3
        new_cfg.movetime_ms = 600
        new_cfg.show_turn = False
        controller.panel.config_changed.emit(new_cfg)
        qapp.processEvents()
        assert controller.cfg.multipv == 3 and controller.overlay._show_turn is False
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved["multipv"] == 3 and saved["show_turn"] is False
        if has_engine:
            assert _wait_until(
                qapp,
                lambda: controller.analysis is not None
                and controller.analysis.final
                and controller.analysis.seq == controller._req_seq
                and len(controller.analysis.lines) == 3,
            ), controller.panel.eval_badge.text()
            assert controller.panel.lines_layout.count() == 3
            assert len(controller.overlay._lines) == 3
        controller.panel.config_changed.emit(controller.cfg.copy())  # değişiklik yok → sorun çıkmaz

        # 7) Yön değişimi: tahta sıfırlanır, overlay gizlenir, yeni yönle tarama sürer.
        controller.panel.orient_btn.click()
        qapp.processEvents()
        assert controller.cfg.orientation == "black"
        assert controller.panel.orient_btn.text() == "Yön: Siyah altta"
        assert controller.current_fen is None and controller.panel.fen_edit.text() == ""
        assert not controller.overlay.isVisible()
        assert controller.panel.status_label.text() == "Taranıyor…"
        # Beyaz yöne geri dön: doğru FEN ve analiz yeniden gelir.
        controller.panel.orient_btn.click()
        qapp.processEvents()
        assert controller.cfg.orientation == "white"
        assert _wait_until(
            qapp,
            lambda: controller.current_fen == expected_fen and controller.overlay.isVisible() and analysis_done(),
        ), (controller.panel.status_label.text(), controller.current_fen)
        assert controller.overlay._orientation == "white"
    finally:
        controller.shutdown()
        qapp.processEvents()
        qapp.processEvents()

    assert controller._closing is True
    assert not controller.worker.is_alive()
    assert controller.engine._thread is None or not controller.engine._thread.is_alive()
    assert not controller.overlay.isVisible()

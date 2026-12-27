"""Canlı kontrol paneli: tahta önizlemesi, FEN, sıra, değerlendirme, varyasyonlar ve ayarlar."""

from __future__ import annotations

import html

import numpy as np
from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .book import list_books
from .config import CAPTURE_MODES, Config

_CAPTURE_LABELS = {
    "auto": "Otomatik (önce tarayıcı penceresi, gerekirse tüm ekran)",
    "window": "Yalnızca tarayıcı penceresi",
    "workspace": "Tüm ekran (overlay yakalama sırasında boşaltılır)",
}

_STYLE = """
QWidget { background-color: #15171c; color: #e5e7eb; font-size: 13px; }
QFrame#card { background-color: #1b1e25; border: 1px solid #2a2e3a; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 19px; font-weight: 700; color: #f9fafb; }
QLabel#dim { color: #8b93a3; font-size: 12px; }
QLabel#preview { background-color: #0d0f13; border: 1px solid #262a35; border-radius: 10px; color: #6b7280; }
QLineEdit { background-color: #0e1015; border: 1px solid #2a2e3a; border-radius: 7px; padding: 6px 8px; font-family: monospace; font-size: 12px; color: #d1d5db; selection-background-color: #2563eb; }
QLineEdit:read-only { color: #cbd5e1; }
QPushButton { background-color: #232733; border: 1px solid #333949; border-radius: 8px; padding: 7px 10px; color: #e5e7eb; }
QPushButton:hover { background-color: #2c3140; }
QPushButton:pressed { background-color: #1f2330; }
QPushButton#primary { background-color: #14532d; border-color: #1f7a45; color: #dcfce7; font-weight: 600; }
QPushButton#primary:hover { background-color: #166534; }
QPushButton#primary[off="true"] { background-color: #1f2937; border-color: #374151; color: #e5e7eb; }
QPushButton#auto[on="true"] { background-color: #7f1d1d; border-color: #b91c1c; color: #fee2e2; font-weight: 600; }
QPushButton#auto[on="true"]:hover { background-color: #991b1b; }
QSpinBox, QComboBox { background-color: #0e1015; border: 1px solid #2a2e3a; border-radius: 7px; padding: 5px 7px; color: #e5e7eb; }
QComboBox QAbstractItemView { background-color: #1b1e25; selection-background-color: #334155; }
QDialog { background-color: #15171c; }
QToolTip { background-color: #1f2330; color: #e5e7eb; border: 1px solid #374151; }
"""


def _fmt_badge_style(bg: str, fg: str) -> str:
    return f"background-color: {bg}; color: {fg}; border-radius: 10px; padding: 4px 10px; font-weight: 600; font-size: 12px;"


class ConfigDialog(QDialog):
    """Motor, tarama ve yakalama ayarları penceresi."""

    def __init__(self, cfg: Config, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("aychess — Ayarlar")
        self.setModal(True)
        self.setMinimumWidth(430)
        self._base = cfg.copy()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(10)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        layout.addLayout(grid)
        row = 0

        grid.addWidget(QLabel("Stockfish yolu"), row, 0)
        self.path_edit = QLineEdit(cfg.engine_path)
        self.path_edit.setFont(self.font())
        self.path_edit.setStyleSheet("font-family: inherit; font-size: 13px;")
        grid.addWidget(self.path_edit, row, 1)
        browse = QPushButton("Gözat…")
        browse.clicked.connect(self._browse)
        grid.addWidget(browse, row, 2)
        row += 1

        grid.addWidget(QLabel("Derinlik"), row, 0)
        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(0, 40)
        self.depth_spin.setSpecialValueText("sınırsız")
        self.depth_spin.setSuffix(" hamle")
        self.depth_spin.setValue(cfg.depth)
        grid.addWidget(self.depth_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Düşünme süresi"), row, 0)
        self.time_spin = QSpinBox()
        self.time_spin.setRange(0, 60000)
        self.time_spin.setSingleStep(100)
        self.time_spin.setSuffix(" ms")
        self.time_spin.setSpecialValueText("sınırsız")
        self.time_spin.setValue(cfg.movetime_ms)
        grid.addWidget(self.time_spin, row, 1, 1, 2)
        row += 1

        hint = QLabel("Derinlik ve süreden hangisi önce dolarsa analiz durur (0 = o sınırı kaldır).")
        hint.setObjectName("dim")
        hint.setWordWrap(True)
        grid.addWidget(hint, row, 0, 1, 3)
        row += 1

        grid.addWidget(QLabel("Varyasyon (MultiPV)"), row, 0)
        self.multipv_spin = QSpinBox()
        self.multipv_spin.setRange(1, 5)
        self.multipv_spin.setValue(cfg.multipv)
        grid.addWidget(self.multipv_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Tarama aralığı"), row, 0)
        self.scan_spin = QSpinBox()
        self.scan_spin.setRange(150, 5000)
        self.scan_spin.setSingleStep(50)
        self.scan_spin.setSuffix(" ms")
        self.scan_spin.setValue(cfg.scan_interval_ms)
        grid.addWidget(self.scan_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Yakalama modu"), row, 0)
        self.mode_combo = QComboBox()
        for mode in CAPTURE_MODES:
            self.mode_combo.addItem(_CAPTURE_LABELS[mode], mode)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(cfg.capture_mode)))
        grid.addWidget(self.mode_combo, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Motor iş parçacığı"), row, 0)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, 64)
        self.threads_spin.setSpecialValueText("otomatik")
        self.threads_spin.setValue(cfg.engine_threads)
        grid.addWidget(self.threads_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Hash belleği"), row, 0)
        self.hash_spin = QSpinBox()
        self.hash_spin.setRange(16, 4096)
        self.hash_spin.setSingleStep(16)
        self.hash_spin.setSuffix(" MB")
        self.hash_spin.setValue(cfg.hash_mb)
        grid.addWidget(self.hash_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Otomatik oynatma"), row, 0)
        input_row = QHBoxLayout()
        input_row.setSpacing(12)
        self.drag_radio = QRadioButton("Sürükle-bırak")
        self.click_radio = QRadioButton("İki kez tıkla")
        self.input_group = QButtonGroup(self)
        self.input_group.addButton(self.drag_radio)
        self.input_group.addButton(self.click_radio)
        (self.drag_radio if cfg.auto_play_input == "drag" else self.click_radio).setChecked(True)
        input_row.addWidget(self.drag_radio)
        input_row.addWidget(self.click_radio)
        input_row.addStretch()
        grid.addLayout(input_row, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Oynatma gecikmesi"), row, 0)
        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 5000)
        self.delay_spin.setSingleStep(50)
        self.delay_spin.setSuffix(" ms")
        self.delay_spin.setSpecialValueText("anında")
        self.delay_spin.setValue(cfg.auto_play_delay_ms)
        self.delay_spin.setToolTip("Hamleyi oynamadan önce beklenecek süre. Küçük değer = daha hızlı.")
        grid.addWidget(self.delay_spin, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("Açılış kitabı"), row, 0)
        self.book_combo = QComboBox()
        self.book_combo.addItem("Yok", "")
        names = list_books()
        for name in names:
            self.book_combo.addItem(name, name)
        if cfg.book and cfg.book not in names:
            # Seçili kitap dosyası bulunamasa da seçimi koru.
            self.book_combo.addItem(cfg.book, cfg.book)
        self.book_combo.setCurrentIndex(max(0, self.book_combo.findData(cfg.book)))
        self.book_combo.setToolTip("Books/ klasöründeki .book dosyaları; kitapta olmayan pozisyonlar Stockfish'e verilir.")
        grid.addWidget(self.book_combo, row, 1, 1, 2)
        row += 1

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Vazgeç")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Kaydet")
        ok.setObjectName("primary")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(ok)
        layout.addSpacing(4)
        layout.addLayout(buttons)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Stockfish çalıştırılabilir dosyası", self.path_edit.text())
        if path:
            self.path_edit.setText(path)

    def result_config(self) -> Config:
        cfg = self._base.copy()
        cfg.engine_path = self.path_edit.text().strip() or cfg.engine_path
        cfg.depth = int(self.depth_spin.value())
        cfg.movetime_ms = int(self.time_spin.value())
        cfg.multipv = int(self.multipv_spin.value())
        cfg.scan_interval_ms = int(self.scan_spin.value())
        cfg.capture_mode = str(self.mode_combo.currentData())
        cfg.engine_threads = int(self.threads_spin.value())
        cfg.hash_mb = int(self.hash_spin.value())
        cfg.auto_play_input = "drag" if self.drag_radio.isChecked() else "click"
        cfg.auto_play_delay_ms = int(self.delay_spin.value())
        cfg.book = str(self.book_combo.currentData())
        return cfg.normalized()


class Panel(QWidget):
    """Ana kontrol paneli penceresi."""

    scan_toggled = Signal(bool)  # yeni enabled değeri
    orientation_toggled = Signal()
    overlay_toggled = Signal(bool)  # yeni overlay_enabled değeri
    always_on_top_toggled = Signal(bool)  # yeni always_on_top değeri
    opponent_move_toggled = Signal(bool)  # yeni show_opponent_move değeri
    auto_play_toggled = Signal(bool)  # yeni auto_play değeri
    config_changed = Signal(object)  # Config
    closed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("aychess Paneli")
        self.setStyleSheet(_STYLE)
        self.setFixedWidth(404)
        self._cfg = Config()

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(9)

        # Başlık + durum
        header = QHBoxLayout()
        title = QLabel("♞ aychess")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()
        self.status_label = QLabel("Hazır")
        self.status_label.setObjectName("dim")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.status_label)
        root.addLayout(header)

        # Tahta önizleme
        self.preview = QLabel("Tahta aranıyor…")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedHeight(288)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        root.addWidget(self.preview)

        # Rozetler: sıra + değerlendirme
        badges = QHBoxLayout()
        badges.setSpacing(8)
        self.turn_badge = QLabel("Sıra: —")
        self.eval_badge = QLabel("Değerlendirme: —")
        badges.addWidget(self.turn_badge)
        badges.addWidget(self.eval_badge)
        badges.addStretch()
        root.addLayout(badges)
        self._set_badge(self.turn_badge, "Sıra: —", "#1f2937", "#cbd5e1")
        self._set_badge(self.eval_badge, "Değerlendirme: —", "#1f2937", "#cbd5e1")

        # FEN
        fen_row = QHBoxLayout()
        fen_label = QLabel("FEN")
        fen_label.setObjectName("dim")
        fen_row.addWidget(fen_label)
        self.fen_edit = QLineEdit()
        self.fen_edit.setReadOnly(True)
        self.fen_edit.setPlaceholderText("—")
        self.fen_edit.setCursorPosition(0)
        self.fen_edit.setToolTip("FEN (kopyalamak için seçin)")
        fen_row.addWidget(self.fen_edit, 1)
        root.addLayout(fen_row)

        self.meta_label = QLabel("")
        self.meta_label.setObjectName("dim")
        root.addWidget(self.meta_label)

        # Motor varyasyonları
        self.lines_frame = QFrame()
        self.lines_frame.setObjectName("card")
        self.lines_layout = QVBoxLayout(self.lines_frame)
        self.lines_layout.setContentsMargins(10, 8, 10, 8)
        self.lines_layout.setSpacing(6)
        self.lines_frame.setMinimumHeight(78)
        root.addWidget(self.lines_frame)
        self._set_lines_message("Analiz bekleniyor…")

        # Kontroller
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.start_btn = QPushButton("Duraklat")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self._on_start_clicked)
        row1.addWidget(self.start_btn, 1)
        self.orient_btn = QPushButton("Yön: Beyaz altta")
        self.orient_btn.clicked.connect(self.orientation_toggled.emit)
        row1.addWidget(self.orient_btn, 1)
        root.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.overlay_btn = QPushButton("Overlay: Açık")
        self.overlay_btn.clicked.connect(self._on_overlay_clicked)
        row2.addWidget(self.overlay_btn, 1)
        self.always_on_top_btn = QPushButton("Her zaman üstte: Kapalı")
        self.always_on_top_btn.setToolTip(
            "Panel ve okları (overlay) diğer uygulamaların (örn. tarayıcı) üzerinde tutar;\n"
            "başka bir pencereye tıklasanız bile alta inmez."
        )
        self.always_on_top_btn.clicked.connect(self._on_always_on_top_clicked)
        row2.addWidget(self.always_on_top_btn, 1)
        root.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(8)
        self.opponent_btn = QPushButton("Rakip hamlesi: Açık")
        self.opponent_btn.setToolTip(
            "Kapatınca, sıra rakipteyken motorun en iyi hamlesi oklarla çizilmez.\n"
            "Senin rengin tahta yönüdür (alttaki taraf)."
        )
        self.opponent_btn.clicked.connect(self._on_opponent_clicked)
        row3.addWidget(self.opponent_btn, 1)
        self.settings_btn = QPushButton("Ayarlar…")
        self.settings_btn.clicked.connect(self._open_settings)
        row3.addWidget(self.settings_btn, 1)
        root.addLayout(row3)

        row4 = QHBoxLayout()
        row4.setSpacing(8)
        self.auto_btn = QPushButton("Otomatik oyna: Kapalı")
        self.auto_btn.setObjectName("auto")
        self.auto_btn.setProperty("on", "false")
        self.auto_btn.setToolTip(
            "Açıkken, sıra sana geldiğinde motorun en iyi hamlesi tahtada otomatik oynanır.\n"
            "Senin rengin tahta yönüdür (alttaki taraf)."
        )
        self.auto_btn.clicked.connect(self._on_auto_play_clicked)
        row4.addWidget(self.auto_btn, 1)
        root.addLayout(row4)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt adı)
        self.closed.emit()
        super().closeEvent(event)

    # ---- Genel API --------------------------------------------------------

    def set_config(self, cfg: Config) -> None:
        self._cfg = cfg.copy()
        self.start_btn.setText("Duraklat" if cfg.enabled else "Başlat")
        self.start_btn.setProperty("off", "false" if cfg.enabled else "true")
        self.start_btn.style().unpolish(self.start_btn)
        self.start_btn.style().polish(self.start_btn)
        self.orient_btn.setText("Yön: Beyaz altta" if cfg.orientation == "white" else "Yön: Siyah altta")
        self.overlay_btn.setText("Overlay: Açık" if cfg.overlay_enabled else "Overlay: Kapalı")
        self.always_on_top_btn.setText("Her zaman üstte: Açık" if cfg.always_on_top else "Her zaman üstte: Kapalı")
        self.opponent_btn.setText("Rakip hamlesi: Açık" if cfg.show_opponent_move else "Rakip hamlesi: Kapalı")
        self.auto_btn.setText("Otomatik oyna: Açık" if cfg.auto_play else "Otomatik oyna: Kapalı")
        self.auto_btn.setProperty("on", "true" if cfg.auto_play else "false")
        self.auto_btn.style().unpolish(self.auto_btn)
        self.auto_btn.style().polish(self.auto_btn)

    def set_status(self, text: str, kind: str = "info") -> None:
        colors = {"info": "#9ca3af", "ok": "#4ade80", "warn": "#fbbf24", "error": "#f87171"}
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color: {colors.get(kind, colors['info'])}; font-size: 12px;")

    def set_scan_result(self, payload) -> None:
        read = payload.read
        update = payload.update
        self.fen_edit.setText(update.fen)
        self.fen_edit.setCursorPosition(0)
        if update.turn == "w":
            self._set_badge(self.turn_badge, "Sıra: Beyaz", "#f3f4f6", "#111827")
        else:
            self._set_badge(self.turn_badge, "Sıra: Siyah", "#111827", "#e5e7eb")
        self._set_preview(payload)
        source = "pencere" if payload.source == "window" else "tüm ekran"
        win = f" ({payload.window.class_name})" if payload.window and payload.window.class_name else ""
        self.meta_label.setText(
            f"Taş seti: {read.piece_set} • güven {read.confidence:.2f} • {source}{win} • {payload.elapsed_ms:.0f} ms"
        )

    def set_board_lost(self, reason: str) -> None:
        self.preview.clear()
        self.preview.setText("Tahta bulunamadı")
        self.fen_edit.setText("")
        self._set_badge(self.turn_badge, "Sıra: —", "#1f2937", "#cbd5e1")
        self._set_badge(self.eval_badge, "Değerlendirme: —", "#1f2937", "#cbd5e1")
        self.meta_label.setText(reason)
        self._set_lines_message("—")

    def set_analysis_pending(self, message: str = "Analiz ediliyor…") -> None:
        self._set_badge(self.eval_badge, "Değerlendirme: …", "#1f2937", "#cbd5e1")
        self._set_lines_message(message)

    def set_book_pending(self, uci: str) -> None:
        """Açılış kitabından oynanacak hamleyi gösterir (motor sorgulanmaz)."""
        self._set_badge(self.eval_badge, "Kitap", "#1e3a8a", "#dbeafe")
        self._set_lines_message(f"Açılış kitabı: {uci}")

    def set_analysis(self, analysis, game_over_text: str | None = None) -> None:
        if analysis.error:
            self._set_badge(self.eval_badge, "Hata", "#7f1d1d", "#fecaca")
            self._set_lines_message(analysis.error, error=True)
            return
        if game_over_text:
            self._set_badge(self.eval_badge, game_over_text, "#713f12", "#fef08a")
            self._set_lines_message(f"Oyun bitti — {game_over_text}")
            return
        if not analysis.lines:
            self._set_badge(self.eval_badge, "Değerlendirme: —", "#1f2937", "#cbd5e1")
            self._set_lines_message("Analiz ediliyor…" if not analysis.final else "Varyasyon yok")
            return
        best = analysis.lines[0]
        text = f"{best.score_text} (d{analysis.depth})"
        bg, fg = self._score_colors(best.score_text)
        self._set_badge(self.eval_badge, text, bg, fg)
        self._set_lines(analysis.lines)

    # ---- İç yardımcılar ---------------------------------------------------

    def _on_start_clicked(self) -> None:
        self.scan_toggled.emit(not self._cfg.enabled)

    def _on_overlay_clicked(self) -> None:
        self.overlay_toggled.emit(not self._cfg.overlay_enabled)

    def _on_always_on_top_clicked(self) -> None:
        self.always_on_top_toggled.emit(not self._cfg.always_on_top)

    def _on_opponent_clicked(self) -> None:
        self.opponent_move_toggled.emit(not self._cfg.show_opponent_move)

    def _on_auto_play_clicked(self) -> None:
        self.auto_play_toggled.emit(not self._cfg.auto_play)

    def _open_settings(self) -> None:
        dialog = ConfigDialog(self._cfg, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config_changed.emit(dialog.result_config())

    @staticmethod
    def _set_badge(label: QLabel, text: str, bg: str, fg: str) -> None:
        label.setText(text)
        label.setStyleSheet(_fmt_badge_style(bg, fg))

    @staticmethod
    def _score_colors(score_text: str) -> tuple[str, str]:
        if score_text.startswith("#"):
            return "#713f12", "#fef08a"
        if score_text.startswith("-"):
            return "#3b0d0d", "#fca5a5"
        if score_text.startswith("+") and score_text != "+0.00":
            return "#0f2f1d", "#86efac"
        return "#1f2937", "#e5e7eb"

    def _clear_lines(self) -> None:
        while self.lines_layout.count():
            item = self.lines_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)  # hemen görünmez yap; deleteLater ana döngüde siler
                widget.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    def _set_lines_message(self, message: str, error: bool = False) -> None:
        self._clear_lines()
        label = QLabel(message)
        label.setWordWrap(True)
        color = "#f87171" if error else "#8b93a3"
        label.setStyleSheet(f"color: {color}; background: transparent;")
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lines_layout.addWidget(label)
        self.lines_frame.setMinimumHeight(78)

    def _set_lines(self, lines) -> None:
        self._clear_lines()
        metrics = QFontMetrics(self.font())
        width = self.lines_frame.width()
        avail = (width - 24) if width > 200 else 340
        needed = 0
        for line in lines[:3]:
            _, score_fg = self._score_colors(line.score_text)
            san = list(line.san_pv)
            shown = " ".join(html.escape(token) for token in san[:10]) + (" …" if len(san) > 10 else "")
            # Tek etiket + sarılan yüksekliği elle hesapla: iç içe layout'lar
            # word-wrap yüksekliğini yaymadığı için satırlar üst üste binerdi.
            text = (
                f'<span style="color:#9ca3af;font-weight:700;">{line.rank}</span>'
                f'&nbsp;&nbsp;<span style="color:{score_fg};font-weight:700;">{html.escape(line.score_text)}</span>'
                f'&nbsp;&nbsp;<span style="color:#e5e7eb;">{shown}</span>'
            )
            plain = f"{line.rank}  {line.score_text}  {san[:10] and ' '.join(san[:10])}"
            height = max(18, metrics.boundingRect(QRect(0, 0, max(80, avail), 0), int(Qt.TextFlag.TextWordWrap), plain).height()) + 4
            label = QLabel(text)
            label.setTextFormat(Qt.TextFormat.RichText)
            label.setWordWrap(True)
            label.setStyleSheet("background: transparent;")
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setToolTip(" ".join(san))
            label.setMinimumHeight(height)
            needed += height
            self.lines_layout.addWidget(label)
        self.lines_frame.setMinimumHeight(max(78, needed + 16))

    def _set_preview(self, payload) -> None:
        read = payload.read
        rect = read.rect
        img = payload.image
        h_img, w_img = img.shape[:2]
        x0, y0 = max(0, rect.x), max(0, rect.y)
        x1, y1 = min(w_img, rect.x + rect.w), min(h_img, rect.y + rect.h)
        if x1 - x0 < 16 or y1 - y0 < 16:
            self.preview.clear()
            self.preview.setText("Tahta bulunamadı")
            return
        crop = np.ascontiguousarray(img[y0:y1, x0:x1])
        ch, cw = crop.shape[:2]
        qimg = QImage(crop.data, cw, ch, 3 * cw, QImage.Format.Format_RGB888).copy()
        # Son hamle vurgulu karelerini ince çerçeveyle işaretle.
        if read.highlights:
            painter = QPainter(qimg)
            pen = QPen(QColor(255, 214, 0, 235))
            pen.setWidthF(max(2.0, cw / 8.0 * 0.04))
            painter.setPen(pen)
            painter.setBrush(QColor(255, 214, 0, 50))
            for row, col in read.highlights:
                sx, sy = cw / 8.0, ch / 8.0
                painter.drawRect(int(col * sx) + 2, int(row * sy) + 2, int(sx) - 4, int(sy) - 4)
            painter.end()
        pix = QPixmap.fromImage(qimg).scaled(
            QSize(268, 268),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pix)

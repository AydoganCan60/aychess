"""Tahta üzerine çizilen şeffaf, tıklama geçirgen overlay penceresi.

KWin Wayland'da denenip doğrulanan pencere bayrakları:
- FramelessWindowHint + showFullScreen(): hedef monitörün tamamını kaplar ve
  normal pencerelerin üzerinde kalır (Wayland'da pencere konumu serbestçe
  seçilemediği için tüm ekran kaplanır, çizimler yalnızca tahtaya yapılır).
- WindowTransparentForInput + WA_TransparentForMouseEvents: fare tıklamaları
  alttaki tarayıcıya geçer.
- WindowDoesNotAcceptFocus + WA_ShowWithoutActivating: klavye odağını almaz.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .engine import Line

# Ok renkleri: (R, G, B, alfa) — en iyi hamle yeşil, sonrakiler mavi/turuncu.
_ARROW_COLORS = {
    1: (34, 197, 94, 230),
    2: (59, 130, 246, 190),
    3: (245, 158, 11, 175),
}
_OUTLINE = (0, 0, 0, 110)
_BADGE_BG = (15, 17, 23, 215)


class OverlayWindow(QWidget):
    """Şeffaf tam ekran katman; tahta dikdörtgeni ve motor çizgileri verilince çizer."""

    def __init__(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.Tool
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowTitle("aychess overlay")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._target_screen = None
        self._suppressed = False  # tüm ekran yakalaması sırasında hiçbir şey çizme
        self._board: tuple[float, float, float, float] | None = None  # masaüstü mantıksal koordinat
        self._orientation = "white"
        self._turn: str | None = None
        self._lines: tuple[Line, ...] = ()
        self._eval_text: str | None = None
        self._show_turn = True
        self._show_eval = True
        # Sıra rozeti metinleri (demo/yerelleştirme için değiştirilebilir).
        self.turn_labels = {"w": "Sıra: Beyaz", "b": "Sıra: Siyah"}

    # ---- Durum -----------------------------------------------------------

    def set_state(
        self,
        *,
        board_rect: tuple[float, float, float, float] | None,
        orientation: str,
        turn: str | None,
        lines: tuple[Line, ...],
        eval_text: str | None,
        show_turn: bool,
        show_eval: bool,
    ) -> None:
        self._board = board_rect
        self._orientation = orientation
        self._turn = turn
        self._lines = tuple(lines[:3])
        self._eval_text = eval_text
        self._show_turn = show_turn
        self._show_eval = show_eval
        self.update()

    def set_suppressed(self, suppressed: bool) -> None:
        """Tüm ekran görüntüsü alınırken overlay içeriğini geçici olarak boşaltır."""
        if self._suppressed != suppressed:
            self._suppressed = suppressed
            self.update()

    def clear(self) -> None:
        self.set_state(
            board_rect=None,
            orientation=self._orientation,
            turn=None,
            lines=(),
            eval_text=None,
            show_turn=self._show_turn,
            show_eval=self._show_eval,
        )

    # ---- Pencere yönetimi ------------------------------------------------

    @property
    def screen(self):
        return self._target_screen

    def show_on(self, screen) -> None:
        """Overlay'i verilen ekranın tamamına yerleştirir (zaten açıksa dokunmaz)."""
        same = self._target_screen is not None and (
            self._target_screen is screen or self._target_screen.name() == screen.name()
        )
        if not same:
            if self.isVisible():
                self.hide()
            self._target_screen = screen
            self.setScreen(screen)
            self.setGeometry(screen.geometry())
            self.showFullScreen()
        elif not self.isVisible():
            self.setGeometry(screen.geometry())
            self.showFullScreen()

    # ---- Çizim -----------------------------------------------------------

    def _square_center(self, square: str, bx: float, by: float, sw: float, sh: float, orientation: str) -> QPointF:
        """Cebirsel kare adını ('e2') ekran-yerel piksel merkezine çevirir."""
        if len(square) != 2 or square[0] not in "abcdefgh" or square[1] not in "12345678":
            raise ValueError(f"geçersiz kare: {square!r}")
        file = ord(square[0]) - ord("a")
        rank = int(square[1]) - 1
        if orientation == "white":
            col, row = file, 7 - rank
        else:
            col, row = 7 - file, rank
        return QPointF(bx + (col + 0.5) * sw, by + (row + 0.5) * sh)

    def _draw_arrow(self, p: QPainter, start: QPointF, end: QPointF, sq: float, color: tuple[int, int, int, int]) -> None:
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return
        ux, uy = dx / length, dy / length
        head_len = 0.36 * sq
        head_half = 0.23 * sq
        s = QPointF(start.x() + ux * 0.24 * sq, start.y() + uy * 0.24 * sq)
        tip = QPointF(end.x() - ux * 0.04 * sq, end.y() - uy * 0.04 * sq)
        base = QPointF(tip.x() - ux * head_len, tip.y() - uy * head_len)
        shaft_end = QPointF(tip.x() - ux * head_len * 0.9, tip.y() - uy * head_len * 0.9)
        px, py = -uy, ux
        head = QPolygonF(
            [
                tip,
                QPointF(base.x() + px * head_half, base.y() + py * head_half),
                QPointF(base.x() - px * head_half, base.y() - py * head_half),
            ]
        )
        width = max(5.0, 0.17 * sq)
        # Koyu kontur: her renkli zeminde okunaklılık için.
        outline_w = width + max(3.0, 0.055 * sq)
        p.setPen(QPen(QColor(*_OUTLINE), outline_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(s, shaft_end)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(*_OUTLINE))
        p.drawPolygon(head)
        # Renkli gövde.
        p.setPen(QPen(QColor(*color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(QColor(*color))
        p.drawLine(s, shaft_end)
        p.drawPolygon(head)

    def _eval_color(self, text: str) -> QColor:
        if text.startswith("#"):
            return QColor(253, 224, 71)
        if text.startswith("+"):
            return QColor(134, 239, 172)
        if text.startswith("-"):
            return QColor(252, 165, 165)
        return QColor(229, 231, 235)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt adı)
        if self._suppressed or self._board is None or self._target_screen is None:
            return
        screen_geom = self._target_screen.geometry()
        dx, dy, dw, dh = self._board
        bx = dx - screen_geom.x()
        by = dy - screen_geom.y()
        if dw < 32 or dh < 32:
            return
        sw, sh = dw / 8.0, dh / 8.0
        sq = min(sw, sh)

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # 1) Oklar: ikincil varyasyonlar altta, en iyi hamle en üstte.
        for line in sorted(self._lines, key=lambda ln: ln.rank, reverse=True):
            uci = line.first_uci
            if len(uci) < 4:
                continue
            try:
                start = self._square_center(uci[:2], bx, by, sw, sh, self._orientation)
                end = self._square_center(uci[2:4], bx, by, sw, sh, self._orientation)
            except (ValueError, IndexError):
                continue
            color = _ARROW_COLORS.get(line.rank, _ARROW_COLORS[3])
            self._draw_arrow(p, start, end, sq, color)

        # 2) Bilgi rozetleri (sıra + değerlendirme): tahtanın üstünde, yer
        #    yoksa tahtanın iç üst kenarında.
        badge_h = max(24.0, min(46.0, sq * 0.42))
        font_px = max(11, int(round(badge_h * 0.46)))
        font = QFont()
        font.setPixelSize(font_px)
        font.setWeight(QFont.Weight.DemiBold)
        p.setFont(font)
        fm = QFontMetrics(font)
        pad_x = badge_h * 0.50
        gap = max(6.0, badge_h * 0.20)
        dot = badge_h * 0.40

        items: list[tuple[str, QColor | None, QColor]] = []
        if self._show_turn and self._turn in ("w", "b"):
            label = self.turn_labels.get(self._turn, self._turn)
            items.append((label, QColor(245, 245, 245) if self._turn == "w" else QColor(20, 20, 20), QColor(240, 240, 240)))
        if self._show_eval and self._eval_text:
            items.append((self._eval_text, None, self._eval_color(self._eval_text)))
        if items:
            widths = []
            for text, dot_color, _ in items:
                w = fm.horizontalAdvance(text) + 2 * pad_x + ((dot + badge_h * 0.22) if dot_color is not None else 0.0)
                widths.append(w)
            total = sum(widths) + gap * (len(items) - 1)
            x = max(4.0, min(bx, screen_geom.width() - total - 4.0))
            y = by - badge_h - max(6.0, badge_h * 0.22)
            if y < 4.0:
                y = by + max(6.0, badge_h * 0.22)
            for (text, dot_color, text_color), w in zip(items, widths):
                rect = QRectF(x, y, w, badge_h)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(*_BADGE_BG))
                p.drawRoundedRect(rect, badge_h / 2.0, badge_h / 2.0)
                tx = x + pad_x
                if dot_color is not None:
                    cy = y + badge_h / 2.0
                    cx = tx + dot / 2.0
                    p.setBrush(dot_color)
                    p.setPen(QPen(QColor(0, 0, 0, 180) if dot_color.lightness() > 128 else QColor(230, 230, 230, 220), max(1.2, badge_h * 0.055)))
                    p.drawEllipse(QPointF(cx, cy), dot / 2.0, dot / 2.0)
                    tx += dot + badge_h * 0.22
                p.setPen(text_color)
                p.drawText(QRectF(tx, y, w - (tx - x) - pad_x * 0.6, badge_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
                x += w + gap
        p.end()

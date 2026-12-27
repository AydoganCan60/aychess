"""Kodsal demo/özellik videoları üretir (docs/en, docs/tr).

Sentetik bir tarayıcı sayfası + satranç tahtası çizilir; gerçek Stockfish
analiziyle overlay okları ve canlı panel oluşturulur; kareler ffmpeg ile
mp4/gif'e çevrilir. Ekran görüntüsü / canlı oturum gerekmez (offscreen Qt).

Kullanım::

    QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/make_demo.py [en|tr|all]
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synth import compose_page, render_board  # noqa: E402

from aychess.autoplay import square_center  # noqa: E402
from aychess.board_detect import BoardRect  # noqa: E402
from aychess.engine import Line, analyze_sync  # noqa: E402
from aychess.gamestate import PositionUpdate  # noqa: E402
from aychess.overlay import OverlayWindow  # noqa: E402
from aychess.panel import Panel  # noqa: E402
from aychess.pieces import PieceLibrary, SquareGuess  # noqa: E402
from aychess.recognizer import BoardRead  # noqa: E402
from aychess.scanner import ScanPayload  # noqa: E402

FPS = 30
FRAME_W, FRAME_H = 1600, 900
PAGE_W, PAGE_H = 940, 780
PAGE_AT = (40, 90)
BOARD_SIZE = 700
BOARD_IN_PAGE = (120, 40)
PANEL_AT = (1010, 90)
FONT = "DejaVu Sans"

MOVES = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "b2b4", "c5b4", "c2c3", "b4a5", "d2d4", "e5d4"]

STR = {
    "en": {
        "subtitle": "live chess analysis · transparent click-through overlay",
        "turn": {"w": "Turn: White", "b": "Turn: Black"},
        "buttons": {
            "start": "Pause", "orient": "Side: White bottom", "overlay": "Overlay: On",
            "aot": "Always on top: Off", "opp": "Opponent move: On", "auto": "Auto-play: Off",
            "settings": "Settings…",
        },
        "ready": "Ready",
        "meta": "Piece set: {s} · conf {c} · window · {ms} ms",
        "book_badge": "Book",
        "book_msg": "Opening book: {uci}",
        "cap_overlay": "Transparent overlay · best move + eval",
        "cap_opp_on": "Opponent move: shown",
        "cap_opp_off": "Opponent move: hidden",
        "cap_auto": "Auto-play · drag or click · adjustable delay",
        "cap_book": "Opening book (Basic/GM) before Stockfish",
        "cap_aot": "Always on top · stays above other windows",
    },
    "tr": {
        "subtitle": "canlı satranç analizi · şeffaf tıklama-geçirgen overlay",
        "turn": {"w": "Sıra: Beyaz", "b": "Sıra: Siyah"},
        "buttons": {
            "start": "Duraklat", "orient": "Yön: Beyaz altta", "overlay": "Overlay: Açık",
            "aot": "Her zaman üstte: Kapalı", "opp": "Rakip hamlesi: Açık", "auto": "Otomatik oyna: Kapalı",
            "settings": "Ayarlar…",
        },
        "ready": "Hazır",
        "meta": "Taş seti: {s} · güven {c} · pencere · {ms} ms",
        "book_badge": "Kitap",
        "book_msg": "Açılış kitabı: {uci}",
        "cap_overlay": "Şeffaf overlay · en iyi hamle + değerlendirme",
        "cap_opp_on": "Rakip hamlesi: gösteriliyor",
        "cap_opp_off": "Rakip hamlesi: gizli",
        "cap_auto": "Otomatik oyna · sürükle veya tıkla · ayarlanabilir gecikme",
        "cap_book": "Önce açılış kitabı (Basic/GM), sonra Stockfish",
        "cap_aot": "Her zaman üstte · diğer pencerelerin üzerinde kalır",
    },
}


class FakeScreen:
    def __init__(self, rect):
        self._rect = QRect(*rect)

    def name(self) -> str:
        return "demo"

    def geometry(self) -> QRect:
        return self._rect


def _to_rgb(pixmap: QPixmap) -> np.ndarray:
    img = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
    buf = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(img.height(), img.bytesPerLine())
    return buf[:, : img.width() * 3].reshape(img.height(), img.width(), 3).copy()


def _to_rgba(pixmap: QPixmap) -> np.ndarray:
    img = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    buf = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(img.height(), img.bytesPerLine())
    return buf[:, : img.width() * 4].reshape(img.height(), img.width(), 4).copy()


def paste_rgba(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    roi = canvas[y : y + h, x : x + w].astype(np.float32)
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    canvas[y : y + h, x : x + w] = (roi * (1 - alpha) + rgba[..., :3].astype(np.float32) * alpha + 0.5).astype(np.uint8)


def qpaint(canvas: np.ndarray, fn) -> np.ndarray:
    """Kare üzerinde QPainter ile çizim yapmak için yardımcı."""
    h, w = canvas.shape[:2]
    img = QImage(np.ascontiguousarray(canvas).data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    fn(p, w, h)
    p.end()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8).reshape(h, img.bytesPerLine())
    return buf[:, : w * 3].reshape(h, w, 3).copy()


def last_move_cells(uci: str | None) -> list[tuple[int, int]]:
    if not uci or len(uci) < 4:
        return []
    cells = []
    for sq in (uci[:2], uci[2:4]):
        cells.append((7 - (int(sq[1]) - 1), ord(sq[0]) - ord("a")))
    return cells


class Renderer:
    def __init__(self, lang: str):
        self.lang = lang
        self.s = STR[lang]
        self.library = PieceLibrary()
        self.overlay = OverlayWindow()
        self.overlay._target_screen = FakeScreen((0, 0, PAGE_W, PAGE_H))
        self.overlay._orientation = "white"
        self.overlay.turn_labels = dict(self.s["turn"])
        self.panel = Panel()
        self.panel.show()
        self._localize_buttons()
        QApplication.instance().processEvents()

    def _localize_buttons(self) -> None:
        b = self.s["buttons"]
        self.panel.start_btn.setText(b["start"])
        self.panel.orient_btn.setText(b["orient"])
        self.panel.overlay_btn.setText(b["overlay"])
        self.panel.always_on_top_btn.setText(b["aot"])
        self.panel.opponent_btn.setText(b["opp"])
        self.panel.auto_btn.setText(b["auto"])
        self.panel.settings_btn.setText(b["settings"])

    def frame(
        self,
        fen: str,
        uci: str | None,
        analysis,
        *,
        show_arrows: bool = True,
        book_move: str | None = None,
        caption: str = "",
        cursor: tuple[float, float] | None = None,
        cursor_down: bool = False,
    ) -> np.ndarray:
        turn = fen.split()[1]
        board_img = render_board(
            fen.split()[0], set_id="lichess-cburnett", size=BOARD_SIZE, theme="green",
            highlights=tuple(s for s in ([uci[:2], uci[2:4]] if uci else [])), library=self.library,
        )
        page = compose_page(board_img, position=BOARD_IN_PAGE, canvas=(PAGE_W, PAGE_H), decorate=True)

        lines = tuple(analysis.lines) if (analysis is not None and not analysis.error) else ()
        if book_move and not lines:
            # Kitap hamlesini ok olarak göster (gerçek uygulamadaki gibi).
            lines = (Line(rank=1, score_cp=None, mate=None, depth=0, uci_pv=(book_move,), san_pv=()),)
        if not show_arrows:
            lines = ()
        if analysis is not None and analysis.lines and not analysis.error:
            eval_text = f"{analysis.lines[0].score_text} · d{analysis.depth}"
        elif book_move:
            eval_text = self.s["book_badge"]
        else:
            eval_text = "—"
        self.overlay.set_state(
            board_rect=(float(BOARD_IN_PAGE[0]), float(BOARD_IN_PAGE[1]), float(BOARD_SIZE), float(BOARD_SIZE)),
            orientation="white",
            turn=turn,
            lines=lines,
            eval_text=eval_text,
            show_turn=True,
            show_eval=True,
        )

        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        frame[:] = (11, 13, 16)
        paste_rgba(frame, np.dstack([page, np.full(page.shape[:2], 255, np.uint8)]), *PAGE_AT)
        ov_pm = QPixmap(PAGE_W, PAGE_H)
        ov_pm.fill(QColor(0, 0, 0, 0))
        self.overlay.resize(PAGE_W, PAGE_H)
        self.overlay.render(ov_pm)
        paste_rgba(frame, _to_rgba(ov_pm), *PAGE_AT)

        # Panel
        payload = self._payload(fen, page, uci)
        self.panel.set_scan_result(payload)
        if book_move:
            self.panel.set_book_pending(book_move)
        elif analysis is not None and not analysis.error:
            self.panel.set_analysis(analysis, None)
        self._localize_panel_state(turn, book_move)
        # İçerik değişince layout'u tazele; yoksa panel boyutu eski kalıp öğeler üst üste biner.
        self.panel.layout().invalidate()
        self.panel.updateGeometry()
        for _ in range(2):
            QApplication.instance().processEvents()
        self.panel.resize(self.panel.width(), self.panel.sizeHint().height())
        self.panel.layout().activate()
        for _ in range(3):
            QApplication.instance().processEvents()
        panel_pm = self.panel.grab()
        panel_rgba = np.dstack([_to_rgb(panel_pm), np.full((panel_pm.height(), panel_pm.width()), 255, np.uint8)])
        paste_rgba(frame, panel_rgba, *PANEL_AT)

        def paint(p, w, h):
            title = QFont(FONT)
            title.setPixelSize(30)
            title.setWeight(QFont.Weight.DemiBold)
            p.setFont(title)
            p.setPen(QColor(249, 250, 251))
            p.drawText(40, 60, "♞ aychess")
            sub = QFont(FONT)
            sub.setPixelSize(17)
            p.setFont(sub)
            p.setPen(QColor(139, 147, 163))
            p.drawText(215, 60, self.s["subtitle"])
            if caption:
                cap = QFont(FONT)
                cap.setPixelSize(21)
                cap.setWeight(QFont.Weight.DemiBold)
                p.setFont(cap)
                fm = p.fontMetrics()
                tw = fm.horizontalAdvance(caption)
                x = (w - tw) // 2
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(20, 22, 28, 235))
                p.drawRoundedRect(x - 22, h - 66, tw + 44, 44, 12, 12)
                p.setPen(QColor(74, 222, 128))
                p.drawText(x, h - 36, caption)
            if cursor is not None:
                cx, cy = PAGE_AT[0] + cursor[0], PAGE_AT[1] + cursor[1]
                p.setPen(QPen(QColor(10, 10, 10, 220), 3))
                p.setBrush(QColor(255, 255, 255, 235) if not cursor_down else QColor(120, 200, 255, 245))
                p.drawEllipse(int(cx) - 11, int(cy) - 11, 22, 22)

        return qpaint(frame, paint)

    def _payload(self, fen: str, page: np.ndarray, uci: str | None) -> ScanPayload:
        bx, by, bw, bh = BOARD_IN_PAGE[0], BOARD_IN_PAGE[1], BOARD_SIZE, BOARD_SIZE
        read = BoardRead(
            rect=BoardRect(bx, by, bw, bh),
            placement=fen.split()[0], orientation="white", piece_set="lichess-cburnett", confidence=0.94,
            guesses=[SquareGuess(".", 0.0, ((".", 0.0),)) for _ in range(64)],
            highlights=last_move_cells(uci), turn_hint=fen.split()[1],
        )
        update = PositionUpdate(fen=fen, turn=fen.split()[1], changed=True, tracking=True)
        return ScanPayload(read=read, update=update, desktop_rect=(float(bx), float(by), float(bw), float(bh)),
                           image=page, source="window", window=None, elapsed_ms=42.0)

    def _localize_panel_state(self, turn: str, book_move: str | None = None) -> None:
        p = self.panel
        p.set_status(self.s["ready"])
        if turn == "w":
            Panel._set_badge(p.turn_badge, self.s["turn"]["w"], "#f3f4f6", "#111827")
        else:
            Panel._set_badge(p.turn_badge, self.s["turn"]["b"], "#111827", "#e5e7eb")
        p.meta_label.setText(self.s["meta"].format(s="lichess-cburnett", c="0.94", ms="42"))
        if book_move:
            Panel._set_badge(p.eval_badge, self.s["book_badge"], "#1e3a8a", "#dbeafe")
            p._set_lines_message(self.s["book_msg"].format(uci=book_move))


def build_positions() -> list[tuple[str, str | None]]:
    board = chess.Board()
    out: list[tuple[str, str | None]] = [(board.fen(), None)]
    for uci in MOVES:
        board.push(chess.Move.from_uci(uci))
        out.append((board.fen(), uci))
    return out


def crossfade(a: np.ndarray, b: np.ndarray, steps: int):
    for i in range(1, steps + 1):
        t = i / (steps + 1)
        yield (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t + 0.5).astype(np.uint8)


def encode(frames, out_path: Path, fps: int = FPS) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{FRAME_W}x{FRAME_H}", "-r", str(fps), "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    proc.wait()


def make_gif(mp4: Path, gif: Path, width: int = 1000, fps: int = 12) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4),
         "-vf", f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse", str(gif)],
        check=True,
    )


def _hold(frames: list, frame: np.ndarray, n: int) -> None:
    frames.extend([frame] * n)


def build_demo(rt: Renderer, engine: str) -> list:
    positions = build_positions()
    analyses = [analyze_sync(engine, fen, depth=15, movetime_ms=500, multipv=3, timeout=15) for fen, _ in positions]
    frames: list = []
    holds = [rt.frame(fen, uci, an) for (fen, uci), an in zip(positions, analyses)]
    _hold(frames, holds[0], 22)
    for i, fr in enumerate(holds):
        _hold(frames, fr, 24)
        if i + 1 < len(holds):
            frames.extend(crossfade(fr, holds[i + 1], 5))
    _hold(frames, holds[-1], 30)
    return frames


def build_features(rt: Renderer, engine: str) -> list:
    frames: list = []
    cap = rt.s
    mid = "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 6 8"
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    start = chess.STARTING_FEN
    a_mid = analyze_sync(engine, mid, depth=15, movetime_ms=600, multipv=3, timeout=15)
    a_after = analyze_sync(engine, after_e4, depth=15, movetime_ms=600, multipv=3, timeout=15)
    a_start = analyze_sync(engine, start, depth=15, movetime_ms=600, multipv=3, timeout=15)

    # 1) Overlay
    f = rt.frame(mid, None, a_mid, caption=cap["cap_overlay"])
    _hold(frames, f, 60)

    # 2) Rakip hamlesi göster/gizle (sıra siyahta = rakipte)
    f_on = rt.frame(after_e4, "e2e4", a_after, caption=cap["cap_opp_on"])
    f_off = rt.frame(after_e4, "e2e4", a_after, show_arrows=False, caption=cap["cap_opp_off"])
    _hold(frames, f_on, 50)
    frames.extend(crossfade(f_on, f_off, 6))
    _hold(frames, f_off, 40)
    frames.extend(crossfade(f_off, f_on, 6))
    _hold(frames, f_on, 20)

    # 3) Otomatik oyna (fare kaynak→hedef, sonra tahta güncellenir)
    src = square_center((BOARD_IN_PAGE[0], BOARD_IN_PAGE[1], BOARD_SIZE, BOARD_SIZE), "white", "e2")
    dst = square_center((BOARD_IN_PAGE[0], BOARD_IN_PAGE[1], BOARD_SIZE, BOARD_SIZE), "white", "e4")
    before = rt.frame(start, None, a_start, caption=cap["cap_auto"], cursor=src)
    _hold(frames, before, 18)
    for i in range(1, 25):
        t = i / 24
        c = (src[0] + (dst[0] - src[0]) * t, src[1] + (dst[1] - src[1]) * t)
        frames.append(rt.frame(start, None, a_start, caption=cap["cap_auto"], cursor=c, cursor_down=True))
    after = rt.frame(after_e4, "e2e4", a_after, caption=cap["cap_auto"])
    frames.extend(crossfade(frames[-1], after, 4))
    _hold(frames, after, 40)

    # 4) Açılış kitabı
    book_move = "d2d4"
    fb = rt.frame(start, None, None, book_move=book_move, caption=cap["cap_book"])
    frames.extend(crossfade(after, fb, 6))
    _hold(frames, fb, 55)

    # 5) Her zaman üstte
    fa = rt.frame(mid, None, a_mid, caption=cap["cap_aot"])
    frames.extend(crossfade(fb, fa, 6))
    _hold(frames, fa, 55)
    return frames


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    langs = ["en", "tr"] if (not args or args[0] == "all") else [args[0]]
    engine = os.environ.get("AYCHESS_ENGINE", "/usr/bin/stockfish")
    if not (Path(engine).is_file() or shutil.which(engine)):
        print(f"Stockfish bulunamadı: {engine}", file=sys.stderr)
        return 1
    if shutil.which("ffmpeg") is None:
        print("ffmpeg bulunamadı", file=sys.stderr)
        return 1

    app = QApplication.instance() or QApplication([])
    for lang in langs:
        out = ROOT / "docs" / lang
        out.mkdir(parents=True, exist_ok=True)
        rt = Renderer(lang)
        print(f"[{lang}] demo…")
        demo = build_demo(rt, engine)
        encode(demo, out / "demo.mp4")
        make_gif(out / "demo.mp4", out / "demo.gif")
        mid = demo[len(demo) // 2]
        QImage(np.ascontiguousarray(mid).data, FRAME_W, FRAME_H, 3 * FRAME_W, QImage.Format.Format_RGB888).save(str(out / "screenshot.png"))
        print(f"[{lang}] features…")
        feats = build_features(rt, engine)
        encode(feats, out / "features.mp4")
        make_gif(out / "features.mp4", out / "features.gif", width=1000)
        rt.panel.deleteLater()
        rt.overlay.deleteLater()
        app.processEvents()
        print(f"[{lang}] tamam → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

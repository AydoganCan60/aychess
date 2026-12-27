"""Testler için sentetik tarayıcı sayfası / satranç tahtası üretici."""

from __future__ import annotations

import cv2
import numpy as np

from aychess.pieces import PieceLibrary, load_rgba, placement_rows

# Yaygın tahta temaları: (açık kare, koyu kare) RGB
THEMES = {
    "green": ((235, 236, 208), (115, 149, 82)),  # chess.com varsayılan
    "brown": ((240, 217, 181), (181, 136, 99)),  # lichess cburnett varsayılan
    "blue": ((222, 227, 230), (140, 162, 173)),
    "wood": ((228, 197, 148), (166, 111, 67)),
    "purple": ((239, 233, 244), (136, 111, 168)),
}

# Testlerde kullanılan gerçekçi FEN'ler (sıra ve haklar dahil)
POSITIONS = {
    "initial": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "italian": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "middlegame": "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 6 8",
    "endgame": "8/5pk1/6p1/3R4/8/6P1/5PK1/8 w - - 0 40",
    "tactics": "r1b2rk1/pp2qppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 9",
    "mate": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1",
    "black_to_move": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
}


def _render_piece(library: PieceLibrary, set_id: str, code: str, size: int, cache: dict) -> np.ndarray:
    key = (set_id, code, size)
    if key not in cache:
        cache[key] = load_rgba(library.files(set_id)[code], size)
    return cache[key]


def render_board(
    placement: str,
    set_id: str = "lichess-cburnett",
    size: int = 800,
    theme: str | tuple[tuple[int, int, int], tuple[int, int, int]] = "green",
    orientation: str = "white",
    highlights: tuple[str, ...] = (),
    highlight_rgb: tuple[int, int, int] = (255, 214, 0),
    highlight_alpha: float = 0.45,
    library: PieceLibrary | None = None,
) -> np.ndarray:
    """Yerleşimden (FEN'in ilk alanı) gerçekçi bir tahta görüntüsü çizer.

    Kare sınırları BoardRect ile aynı yuvarlama kuralıyla hesaplanır; böylece
    kesirli kare boyutlarında (ör. 109.125 px) tarayıcıdaki gibi yumuşak
    kenarlar oluşur.
    """
    library = library or PieceLibrary()
    light, dark = THEMES[theme] if isinstance(theme, str) else theme
    rows = placement_rows(placement)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    cache: dict = {}

    def edge(i: int) -> int:
        return int(round(i * size / 8.0))

    def img_of(br: int, bc: int) -> tuple[int, int]:
        return (br, bc) if orientation == "white" else (7 - br, 7 - bc)

    highlight_cells = set()
    for name in highlights:
        bc = "abcdefgh".index(name[0])
        br = 8 - int(name[1])
        highlight_cells.add(img_of(br, bc))

    for ir in range(8):
        for ic in range(8):
            x0, x1, y0, y1 = edge(ic), edge(ic + 1), edge(ir), edge(ir + 1)
            color = light if (ir + ic) % 2 == 0 else dark
            img[y0:y1, x0:x1] = color
            br, bc = (ir, ic) if orientation == "white" else (7 - ir, 7 - ic)
            code = rows[br][bc]
            # Vurgu (son hamle) taşın altındaki kare zeminini renklendirir;
            # gerçek sitelerdeki gibi taşın kendisi vurgudan etkilenmez.
            if (ir, ic) in highlight_cells:
                region = img[y0:y1, x0:x1].astype(np.float32)
                tint = np.array(highlight_rgb, dtype=np.float32)
                img[y0:y1, x0:x1] = (region * (1 - highlight_alpha) + tint * highlight_alpha + 0.5).astype(np.uint8)
            if code != ".":
                cell_w, cell_h = x1 - x0, y1 - y0
                piece = _render_piece(library, set_id, code, max(cell_w, cell_h), cache)
                if piece.shape[0] != cell_h or piece.shape[1] != cell_w:
                    piece = cv2.resize(piece, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
                # Köşe yuvarlamalarından taşan kısmı kırp.
                h = min(cell_h, piece.shape[0])
                w = min(cell_w, piece.shape[1])
                alpha = piece[:h, :w, 3:4].astype(np.float32) / 255.0
                dst = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
                img[y0:y0 + h, x0:x0 + w] = (dst * (1 - alpha) + piece[:h, :w, :3] * alpha + 0.5).astype(np.uint8)
    return img


def compose_page(
    board_img: np.ndarray | None,
    position: tuple[int, int] = (120, 90),
    canvas: tuple[int, int] = (1400, 980),
    background: tuple[int, int, int] = (49, 46, 43),
    decorate: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Tahtayı sahte bir tarayıcı sayfasının içine yerleştirir."""
    w, h = canvas
    page = np.zeros((h, w, 3), dtype=np.uint8)
    page[:] = background
    if board_img is not None:
        bx, by = position
        bh, bw = board_img.shape[:2]
        if bx < 0 or by < 0 or bx + bw > w or by + bh > h:
            raise ValueError("tahta sayfaya sığmıyor: canvas/position değerlerini büyütün")
    if decorate:
        rng = np.random.default_rng(seed)
        # Üstte tarayıcı çubuğu ve adres kutusu benzeri dikdörtgenler
        page[0:42] = (32, 33, 36)
        page[8:34, w // 4:w // 2] = (58, 60, 66)
        for i in range(6):
            x = 16 + i * 22
            page[17:25, x:x + 12] = (90, 92, 98)
        # Sol menü ve sağ panel
        page[60:h - 20, 12:96] = (36, 35, 34)
        for i in range(7):
            y = 90 + i * 44
            page[y:y + 16, 26:82] = (70 + i * 6, 72, 78)
        rx = min(w - 40, position[0] + board_img.shape[1] + 40) if board_img is not None else w - 360
        if rx + 300 <= w:
            page[80:h - 50, rx:rx + 300] = (38, 37, 36)
            for i in range(10):
                y = 110 + i * 38
                width = int(rng.integers(120, 270))
                page[y:y + 12, rx + 16:rx + 16 + width] = (66, 66, 70)
    if board_img is not None:
        x, y = position
        bh, bw = board_img.shape[:2]
        page[y:y + bh, x:x + bw] = board_img
    return page


def degrade(img: np.ndarray, blur: float = 0.0, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Hafif bulanıklık / sensör gürültüsü ekler (ekran yakalama varyasyonları)."""
    out = img
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if noise > 0:
        rng = np.random.default_rng(seed)
        n = rng.normal(0.0, noise, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return out

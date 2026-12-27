"""Taş şablonları, kare sınıflandırma ve taş seti tanıma.

Her taş seti 12 görselden oluşur (altı taş türü x iki renk). Görseller
``assets/pieces/<site>-<set>/`` altında PNG ya da SVG olabilir.

Sınıflandırma yöntemi
---------------------
Bir karenin arka plan rengi dört köşesindeki küçük yamalardan kestirilir.
Her taş şablonu bu arka planın üzerine alfa kanalıyla bindirilir (yarı
saydam kenarlar ve vurgulu kareler dahil) ve kare görüntüsüyle gri
seviyede karşılaştırılır. Puan::

    puan = 1 - hata(şablon, kare) / hata(düz arka plan, kare)

Boş karede şablonlar arka plandan kötü olduğu için puan negatiftir; doğru
taşta 1'e yaklaşır. Bu yöntem, içi düz siyah/beyaz dolgulu SVG taşlarda
(maske içi korelasyonun sıfır varyans yüzünden çöktüğü durumlar) ve
vurgulanmış (zemini renklenmiş) karelerde de güvenilir çalışır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

TEMPLATE_SIZE = 64
# En iyi eşleşme bu puanın altındaysa kare "boş" sayılır. Boş karelerin
# puanı normalde negatiftir; en düşük kontrastlı gerçek taşlar ~0.25'e iner.
EMPTY_THRESHOLD = 0.25
# Şablon ve kare karşılaştırılırken uygulanan hafif bulanıklık: ekran
# yakalama ölçeklemesi ve anti-aliasing farklarını yumuşatır.
BLUR_SIGMA = 1.0
PIECE_CODES = ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")


def assets_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "pieces"


def _code_from_filename(stem: str) -> str:
    """'wK' / 'wk' -> 'K', 'bP' / 'bp' -> 'p'."""
    color, piece = stem[0].lower(), stem[1].upper()
    return piece if color == "w" else piece.lower()


def load_rgba(path: Path, size: int) -> np.ndarray:
    """Taş görselini size x size RGBA (uint8) olarak yükler."""
    if path.suffix.lower() == ".svg":
        renderer = QSvgRenderer(str(path))
        if not renderer.isValid():
            raise ValueError(f"SVG okunamadı: {path}")
        image = QImage(size, size, QImage.Format.Format_RGBA8888)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        raw = np.frombuffer(image.constBits(), dtype=np.uint8)
        raw = raw.reshape(size, image.bytesPerLine() // 4, 4)
        return raw[:, :size].copy()
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS))


def _luma(rgb: np.ndarray) -> np.ndarray:
    """RGB (..., 3) uint8/float -> gri seviye float32 (aynı ölçek)."""
    rgb = rgb.astype(np.float32)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


@dataclass(frozen=True)
class SquareGuess:
    """Tek karenin sınıflandırma sonucu."""

    code: str  # FEN karakteri ("P".."k") ya da boş kare için "."
    score: float
    candidates: tuple[tuple[str, float], ...]  # tüm taşlar, puana göre azalan

    @property
    def runner_up(self) -> tuple[str, float]:
        return self.candidates[1]


class PieceSet:
    """Tek bir taş setinin önceden hesaplanmış karşılaştırma şablonları."""

    def __init__(self, set_id: str, images: dict[str, np.ndarray], sigma: float = BLUR_SIGMA):
        self.id = set_id
        self._templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for code, rgba in images.items():
            if rgba.shape[:2] != (TEMPLATE_SIZE, TEMPLATE_SIZE):
                raise ValueError(f"{set_id}/{code}: şablon boyutu {TEMPLATE_SIZE} olmalı")
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
            if float(alpha.sum()) < 16.0:
                raise ValueError(f"{set_id}/{code}: taş maskesi çok küçük")
            gray = _luma(rgba[:, :, :3])  # 0..255
            # blur(a * g) ve blur(a) önceden hesaplanır; bindirme doğrusal
            # olduğundan blur(a*g + (1-a)*bg) = ag + (1-a1)*bg.
            ag = cv2.GaussianBlur(alpha * gray, (0, 0), sigma)
            a1 = cv2.GaussianBlur(alpha, (0, 0), sigma)
            self._templates[code] = (ag, a1)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(self._templates)

    def score_squares(self, rgb: np.ndarray, sigma: float = BLUR_SIGMA) -> list[SquareGuess]:
        """(N, T, T, 3) uint8 kare kırpmalarını puanlar."""
        n = rgb.shape[0]
        gray = np.stack([cv2.GaussianBlur(_luma(c), (0, 0), sigma) for c in rgb])
        bg = _corner_background(rgb)  # (N,) float32
        err_empty = np.sqrt(((gray - bg[:, None, None]) ** 2).mean(axis=(1, 2))) + 1e-6
        codes = self.codes
        scores = np.empty((n, len(codes)), dtype=np.float64)
        for j, code in enumerate(codes):
            ag, a1 = self._templates[code]
            comp = ag[None] + (1.0 - a1[None]) * bg[:, None, None]
            err = np.sqrt(((gray - comp) ** 2).mean(axis=(1, 2)))
            scores[:, j] = 1.0 - err / err_empty

        out: list[SquareGuess] = []
        for i in range(n):
            order = np.argsort(-scores[i], kind="stable")
            cands = tuple((codes[j], float(scores[i, j])) for j in order)
            code, best = cands[0]
            if best < EMPTY_THRESHOLD:
                code = "."
            out.append(SquareGuess(code=code, score=best, candidates=cands))
        return out


def _corner_background(rgb: np.ndarray, corner: float = 0.10) -> np.ndarray:
    """Her karenin dört köşesindeki küçük yamaların medyan gri değeri."""
    n, size = rgb.shape[0], rgb.shape[1]
    p = max(2, int(round(size * corner)))
    gray = _luma(rgb)  # (N, T, T)
    patches = np.stack(
        [
            gray[:, :p, :p].mean(axis=(1, 2)),
            gray[:, :p, -p:].mean(axis=(1, 2)),
            gray[:, -p:, :p].mean(axis=(1, 2)),
            gray[:, -p:, -p:].mean(axis=(1, 2)),
        ],
        axis=1,
    )  # (N, 4)
    return np.median(patches, axis=1).astype(np.float32)


class PieceLibrary:
    """assets/pieces altındaki tüm taş setlerini gerektiğinde yükler."""

    def __init__(self, root: Path | None = None, size: int = TEMPLATE_SIZE):
        self.root = Path(root) if root is not None else assets_dir()
        self.size = size
        self._files: dict[str, dict[str, Path]] = {}
        self._sets: dict[str, PieceSet] = {}
        if self.root.is_dir():
            for folder in sorted(self.root.iterdir()):
                if not folder.is_dir():
                    continue
                files: dict[str, Path] = {}
                for f in folder.iterdir():
                    if f.suffix.lower() not in (".svg", ".png") or len(f.stem) != 2:
                        continue
                    code = _code_from_filename(f.stem)
                    if code in PIECE_CODES:
                        files[code] = f
                if len(files) == len(PIECE_CODES):
                    self._files[folder.name] = files

    def set_ids(self) -> list[str]:
        return list(self._files)

    def has(self, set_id: str) -> bool:
        return set_id in self._files

    def files(self, set_id: str) -> dict[str, Path]:
        """Sete ait taş kodu -> görsel dosyası eşlemesi."""
        return dict(self._files[set_id])

    def get(self, set_id: str) -> PieceSet:
        if set_id not in self._files:
            raise KeyError(f"taş seti yok: {set_id}")
        if set_id not in self._sets:
            images = {code: load_rgba(path, self.size) for code, path in self._files[set_id].items()}
            self._sets[set_id] = PieceSet(set_id, images)
        return self._sets[set_id]


def extract_crops(img: np.ndarray, rect, size: int = TEMPLATE_SIZE) -> np.ndarray:
    """64 karenin (satır satır, sol üstten) size x size RGB kırpmalarını döndürür.

    Dönüş: (64, size, size, 3) uint8.
    """
    rgb = np.zeros((64, size, size, 3), dtype=np.uint8)
    h_img, w_img = img.shape[:2]
    i = 0
    for row in range(8):
        for col in range(8):
            x0, y0, x1, y1 = rect.square_box(row, col)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w_img, x1), min(h_img, y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                i += 1
                continue
            patch = img[y0:y1, x0:x1]
            if patch.shape[0] != size or patch.shape[1] != size:
                patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
            rgb[i] = patch
            i += 1
    return rgb


def compress_rows(rows: list[list[str]]) -> str:
    """8x8 FEN taş karakterlerini yerleşim dizesine çevirir."""
    parts: list[str] = []
    for row in rows:
        out: list[str] = []
        empty = 0
        for code in row:
            if code == ".":
                empty += 1
                continue
            if empty:
                out.append(str(empty))
                empty = 0
            out.append(code)
        if empty:
            out.append(str(empty))
        parts.append("".join(out))
    return "/".join(parts)


def placement_rows(placement: str) -> list[list[str]]:
    """FEN yerleşim dizesini 8x8 karakter tablosuna açar (satır 0 = 8. sıra)."""
    rows: list[list[str]] = []
    for rank in placement.split("/"):
        row: list[str] = []
        for ch in rank:
            if ch.isdigit():
                row.extend(["."] * int(ch))
            else:
                row.append(ch)
        if len(row) != 8:
            raise ValueError(f"geçersiz yerleşim satırı: {rank}")
        rows.append(row)
    if len(rows) != 8:
        raise ValueError("geçersiz yerleşim: 8 sıra bekleniyordu")
    return rows


def guesses_to_rows(guesses: list[SquareGuess], orientation: str = "white") -> list[list[str]]:
    """Görüntü sırasındaki 64 tahmini, tahta yönüne göre FEN satırlarına çevirir.

    orientation == "white": beyaz altta (görüntünün üstü 8. sıra).
    orientation == "black": siyah altta (görüntü 180 derece döndürülür).
    """
    if orientation not in ("white", "black"):
        raise ValueError("orientation 'white' ya da 'black' olmalı")
    rows: list[list[str]] = []
    for board_row in range(8):
        img_row = board_row if orientation == "white" else 7 - board_row
        row: list[str] = []
        for board_col in range(8):
            img_col = board_col if orientation == "white" else 7 - board_col
            row.append(guesses[img_row * 8 + img_col].code)
        rows.append(row)
    return rows


def classify_crops(pieces: PieceSet, rgb: np.ndarray) -> list[SquareGuess]:
    """64 kare kırpmasını verilen setle sınıflandırır."""
    return pieces.score_squares(rgb)


def identify_set(
    library: PieceLibrary,
    rgb: np.ndarray,
    only: list[str] | None = None,
    early_exit_fit: float = 0.40,
) -> tuple[str, float, list[SquareGuess]]:
    """Kırpmalara en iyi uyan taş setini bulur.

    Dönüş: (set_id, uyum puanı, o sete ait 64 tahmin). Uyum puanı, kare
    başına ortalama pozitif eşleşme puanıdır. İlk denenen setlerde bu puan
    ``early_exit_fit`` üstüne çıkarsa (belirgin doğru set) tarama durur;
    aksi halde tüm setler denenip en yükseği seçilir.
    """
    if only is not None:
        ids = only
    else:
        # Sık kullanılan setler önce denenir; doğru set erken çıkışı tetikler.
        all_ids = library.set_ids()
        priority = ["chesscom-neo", "lichess-cburnett", "chesscom-classic", "lichess-staunty", "lichess-merida", "lichess-alpha"]
        ids = [s for s in priority if s in all_ids] + [s for s in all_ids if s not in priority]
    best_id = ""
    best_fit = -1.0
    best_guesses: list[SquareGuess] = []
    for set_id in ids:
        if not library.has(set_id):
            continue
        guesses = classify_crops(library.get(set_id), rgb)
        fit = sum(max(0.0, g.score) for g in guesses) / 64.0
        if fit > best_fit:
            best_id, best_fit, best_guesses = set_id, fit, guesses
            if fit >= early_exit_fit:
                break
    if not best_id:
        raise RuntimeError("hiç taş seti bulunamadı (assets/pieces boş olabilir)")
    return best_id, float(best_fit), best_guesses

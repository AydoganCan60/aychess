"""Ekran görüntüsünden tahta okuma: tahtayı bul, taşları tanı, ipuçlarını çıkar."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .board_detect import BoardRect, detect_board, find_highlighted_squares
from .pieces import (
    EMPTY_THRESHOLD,
    PieceLibrary,
    SquareGuess,
    classify_crops,
    compress_rows,
    extract_crops,
    guesses_to_rows,
    identify_set,
)

# Bilinen setle sınıflandırmada güven bunun altına düşerse set yeniden aranır.
REIDENTIFY_CONFIDENCE = 0.70


@dataclass
class BoardRead:
    """Tek kareden okunan tahta bilgisi."""

    rect: BoardRect
    placement: str  # FEN yerleşim dizesi (tahta yönünde)
    orientation: str
    piece_set: str
    confidence: float  # dolu karelerin ortalama eşleşme puanı
    guesses: list[SquareGuess]  # görüntü sırası: satır satır, sol üstten
    highlights: list[tuple[int, int]] = field(default_factory=list)  # görüntü (satır, sütun)
    turn_hint: str | None = None  # son hamle vurgusundan çıkarılan sıra ("w"/"b")
    ep_hint: str | None = None  # son hamle çift adım piyon ise en passant hedef karesi
    valid: bool = True
    repaired: bool = False

    @property
    def piece_count(self) -> int:
        return sum(1 for g in self.guesses if g.code != ".")


def _img_to_board(r: int, c: int, orientation: str) -> tuple[int, int]:
    if orientation == "white":
        return r, c
    return 7 - r, 7 - c


def _square_name(board_row: int, board_col: int) -> str:
    return "abcdefgh"[board_col] + str(8 - board_row)


def _is_valid_rows(rows: list[list[str]]) -> bool:
    """Yerleşimin temel satranç tutarlılığını denetler (sıra/haklar hariç)."""
    flat = "".join("".join(r) for r in rows)
    if flat.count("K") != 1 or flat.count("k") != 1:
        return False
    if any(ch in "Pp" for ch in rows[0]) or any(ch in "Pp" for ch in rows[7]):
        return False
    if sum(1 for ch in flat if ch == "P") > 8 or sum(1 for ch in flat if ch == "p") > 8:
        return False
    if sum(1 for ch in flat if ch.isupper()) > 16 or sum(1 for ch in flat if ch.islower()) > 16:
        return False
    kings = [(r, c) for r in range(8) for c in range(8) if rows[r][c] in "Kk"]
    if len(kings) == 2:
        (r1, c1), (r2, c2) = kings
        if max(abs(r1 - r2), abs(c1 - c2)) <= 1:
            return False
    return True


def _rows_to_grid(guesses: list[SquareGuess], orientation: str) -> list[list[SquareGuess]]:
    """Görüntü sırasındaki tahminleri tahta yönünde 8x8 tabloya yerleştirir."""
    grid: list[list[SquareGuess]] = [[guesses[0]] * 8 for _ in range(8)]
    for br in range(8):
        for bc in range(8):
            ir, ic = _img_to_board(br, bc, orientation)
            grid[br][bc] = guesses[ir * 8 + ic]
    return grid


def _grid_codes(grid: list[list[SquareGuess]]) -> list[list[str]]:
    return [[g.code for g in row] for row in grid]


def _repair_grid(grid: list[list[SquareGuess]], max_suspects: int = 5) -> tuple[list[list[str]], bool] | None:
    """Geçersiz yerleşimi, düşük güvenli karelerin alternatifleriyle düzeltmeyi dener.

    Dönüş: (satırlar, onarıldı_mı) ya da hiçbir geçerli kombinasyon yoksa None.
    """
    rows = _grid_codes(grid)
    if _is_valid_rows(rows):
        return rows, False

    flat = "".join("".join(row) for row in rows)
    white_kings = flat.count("K")
    black_kings = flat.count("k")
    king_cells = [(r, c) for r in range(8) for c in range(8) if rows[r][c] in "Kk"]
    adjacent_kings = (
        len(king_cells) == 2 and max(abs(king_cells[0][0] - king_cells[1][0]), abs(king_cells[0][1] - king_cells[1][1])) <= 1
    )

    # (öncelik, marj, r, c, alternatifler): küçük öncelik ve küçük marj önce.
    suspects: list[tuple[int, float, int, int, list[str]]] = []
    for r in range(8):
        for c in range(8):
            g = grid[r][c]
            alts: list[str] = []
            for code, score in g.candidates[:3]:
                alt = code if score >= EMPTY_THRESHOLD else "."
                if alt != g.code and alt not in alts:
                    alts.append(alt)
            if not alts:
                continue
            priority: int | None = None
            # Arka sırada piyon olamaz: bu kare mutlaka değişmeli.
            if g.code in ("P", "p") and r in (0, 7):
                priority = 0
            elif white_kings != 1 and any(code == "K" for code, _ in g.candidates[:3]):
                priority = 1
            elif black_kings != 1 and any(code == "k" for code, _ in g.candidates[:3]):
                priority = 1
            elif adjacent_kings and g.code in ("K", "k"):
                priority = 1
            if priority is not None:
                margin = g.score - g.runner_up[1] if g.code != "." else g.score
                suspects.append((priority, margin, r, c, alts))

    suspects.sort(key=lambda item: (item[0], item[1]))
    suspects = suspects[:max_suspects]
    if not suspects:
        return None

    def score_for(g: SquareGuess, alt: str) -> float:
        for code, sc in g.candidates:
            if (code if sc >= EMPTY_THRESHOLD else ".") == alt:
                return max(0.0, sc)
        return 0.0

    best: tuple[float, list[list[str]]] | None = None
    choices = [[0] + list(range(1, len(s[4]) + 1)) for s in suspects]
    for combo in itertools.product(*choices):
        trial = [row[:] for row in rows]
        total = 0.0
        for (_prio, _margin, r, c, alts), pick in zip(suspects, combo):
            g = grid[r][c]
            if pick == 0:
                total += g.score if g.code != "." else 0.0
            else:
                trial[r][c] = alts[pick - 1]
                total += score_for(g, alts[pick - 1])
        if _is_valid_rows(trial) and (best is None or total > best[0]):
            best = (total, trial)
    if best is None:
        return None
    return best[1], True


def _infer_last_move(
    guesses: list[SquareGuess],
    highlights: list[tuple[int, int]],
    orientation: str,
) -> tuple[str | None, str | None]:
    """Son hamle vurgusundan sıra ve (varsa) en passant hedef karesini çıkarır.

    Vurgulu iki kareden taş içereni hamlenin hedefidir; oradaki taşın rengi
    hamleyi yapan taraftır, sıra diğer taraftadır.
    """
    if len(highlights) != 2:
        return None, None
    occupied = [(r, c) for r, c in highlights if guesses[r * 8 + c].code != "."]
    if len(occupied) != 1:
        return None, None
    to_r, to_c = occupied[0]
    from_r, from_c = highlights[0] if highlights[1] == occupied[0] else highlights[1]
    code = guesses[to_r * 8 + to_c].code
    mover = "w" if code.isupper() else "b"
    turn = "b" if mover == "w" else "w"
    ep_hint = None
    if code.lower() == "p" and from_c == to_c and abs(from_r - to_r) == 2:
        mid_r = (from_r + to_r) // 2
        br, bc = _img_to_board(mid_r, to_c, orientation)
        ep_hint = _square_name(br, bc)
    return turn, ep_hint


def recognize_board(
    img: np.ndarray,
    orientation: str = "white",
    library: PieceLibrary | None = None,
    set_hint: str | None = None,
) -> BoardRead | None:
    """Görüntüde tahta bulursa taşları tanıyıp BoardRead döndürür, yoksa None."""
    rect = detect_board(img)
    if rect is None:
        return None
    if library is None:
        library = PieceLibrary()
    crops = extract_crops(img, rect)

    guesses: list[SquareGuess] | None = None
    set_id = ""
    if set_hint is not None and library.has(set_hint):
        guesses = classify_crops(library.get(set_hint), crops)
        occupied = [g.score for g in guesses if g.code != "."]
        conf = float(np.mean(occupied)) if occupied else 0.0
        if conf >= REIDENTIFY_CONFIDENCE:
            set_id = set_hint
        else:
            guesses = None
    if guesses is None:
        set_id, _fit, guesses = identify_set(library, crops)

    occupied = [g.score for g in guesses if g.code != "."]
    confidence = float(np.mean(occupied)) if occupied else 0.0

    grid = _rows_to_grid(guesses, orientation)
    repaired = False
    result = _repair_grid(grid)
    if result is not None and result[1]:
        rows, repaired = result
    else:
        rows = _grid_codes(grid)
    valid = _is_valid_rows(rows)

    # Set yanlış seçilmişse ya da onarım tutmadıysa tüm setleri yeniden dene.
    if not valid and set_hint is not None and set_hint == set_id:
        alt_id, _fit, alt_guesses = identify_set(library, crops, only=[s for s in library.set_ids() if s != set_hint])
        alt_grid = _rows_to_grid(alt_guesses, orientation)
        alt_result = _repair_grid(alt_grid)
        if alt_result is not None:
            alt_rows, alt_repaired = alt_result
            alt_valid = _is_valid_rows(alt_rows)
            alt_occ = [g.score for g in alt_guesses if g.code != "."]
            alt_conf = float(np.mean(alt_occ)) if alt_occ else 0.0
            if alt_valid and (not valid or alt_conf > confidence + 0.02):
                set_id, guesses, rows, repaired, valid = alt_id, alt_guesses, alt_rows, alt_repaired, alt_valid
                confidence = alt_conf

    placement = compress_rows(rows)
    highlights = find_highlighted_squares(img, rect)
    turn_hint, ep_hint = _infer_last_move(guesses, highlights, orientation)
    # Onarılan bir kare vurgu çıkarımını bozabilir; bu yüzden ipuçları ham
    # tahminlerden gelir, ancak nadiren yanlış olabilir (gamestate doğrular).

    return BoardRead(
        rect=rect,
        placement=placement,
        orientation=orientation,
        piece_set=set_id,
        confidence=confidence,
        guesses=guesses,
        highlights=highlights,
        turn_hint=turn_hint,
        ep_hint=ep_hint,
        valid=valid,
        repaired=repaired,
    )

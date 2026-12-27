from __future__ import annotations

import numpy as np
import pytest
from synth import POSITIONS, compose_page, render_board

from aychess.board_detect import BoardRect
from aychess.pieces import SquareGuess, compress_rows, placement_rows
from aychess.recognizer import (
    BoardRead,
    _grid_codes,
    _infer_last_move,
    _is_valid_rows,
    _repair_grid,
    _rows_to_grid,
    recognize_board,
)

FEN = {k: v.split()[0] for k, v in POSITIONS.items()}
AFTER_E4_E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR"


def _page(placement: str, set_id="lichess-cburnett", size=720, theme="green", orientation="white", highlights=(), library=None):
    board = render_board(
        placement,
        set_id=set_id,
        size=size,
        theme=theme,
        orientation=orientation,
        highlights=highlights,
        library=library,
    )
    return compose_page(board, position=(200, 140), canvas=(1400, 980))


@pytest.mark.parametrize("orientation", ["white", "black"])
@pytest.mark.parametrize("pos", ["initial", "italian", "middlegame", "endgame", "tactics", "mate", "black_to_move"])
def test_recognize_synthetic_positions(library, orientation, pos):
    placement = FEN[pos]
    page = _page(placement, orientation=orientation, library=library)
    read = recognize_board(page, orientation, library)
    assert read is not None
    assert read.rect == BoardRect(200, 140, 720, 720)
    assert read.placement == placement
    assert read.orientation == orientation
    assert read.piece_set == "lichess-cburnett"
    assert read.valid and not read.repaired
    assert read.confidence > 0.75
    assert read.highlights == [] and read.turn_hint is None and read.ep_hint is None
    assert len(read.guesses) == 64
    assert read.piece_count == sum(1 for ch in placement if ch.isalpha())


@pytest.mark.parametrize(
    "set_id",
    [
        "chesscom-neo",
        "chesscom-classic",
        "lichess-merida",
        "lichess-alpha",
        "chesscom-wood",
        "lichess-leipzig",
        "lichess-pixel",
        "chesscom-glass",
        "chesscom-vintage",
    ],
)
def test_recognize_identifies_piece_set(library, set_id):
    placement = FEN["italian"]
    page = _page(placement, set_id=set_id, theme="brown", library=library)
    read = recognize_board(page, "white", library)
    assert read is not None and read.valid
    assert read.piece_set == set_id
    assert read.placement == placement


def test_recognize_returns_none_without_board(library):
    assert recognize_board(compose_page(None, canvas=(1400, 980)), "white", library) is None


@pytest.mark.parametrize("orientation", ["white", "black"])
def test_last_move_bishop_inference(library, orientation):
    # 3.Bc4 sonrası: hedef kare c4'te beyaz fil var → sıra siyahta.
    page = _page(FEN["italian"], orientation=orientation, highlights=("f1", "c4"), library=library)
    read = recognize_board(page, orientation, library)
    assert read is not None and read.placement == FEN["italian"]
    assert len(read.highlights) == 2
    assert read.turn_hint == "b" and read.ep_hint is None


@pytest.mark.parametrize("orientation", ["white", "black"])
def test_double_pawn_push_infers_ep_square(library, orientation):
    # 1.e4: e2→e4 vurgusu → sıra siyahta, en passant hedefi e3.
    page = _page(FEN["black_to_move"], orientation=orientation, highlights=("e2", "e4"), library=library)
    read = recognize_board(page, orientation, library)
    assert read is not None and read.placement == FEN["black_to_move"]
    assert read.turn_hint == "b" and read.ep_hint == "e3"


@pytest.mark.parametrize("orientation", ["white", "black"])
def test_e4_e5_same_color_highlights_infer_white_turn(library, orientation):
    # 1...e5: e7 ve e5 aynı renk karedir (eski parite kuralı bunu kaçırıyordu).
    page = _page(AFTER_E4_E5, orientation=orientation, highlights=("e7", "e5"), library=library)
    read = recognize_board(page, orientation, library)
    assert read is not None and read.placement == AFTER_E4_E5 and read.valid
    assert read.turn_hint == "w" and read.ep_hint == "e6"


def test_single_selection_highlight_gives_no_turn_hint(library):
    page = _page(FEN["italian"], highlights=("c4",), library=library)
    read = recognize_board(page, "white", library)
    assert read is not None and read.valid and read.highlights == []
    assert read.turn_hint is None and read.ep_hint is None


def test_set_hint_reuses_cached_set_and_falls_back(library):
    page = _page(FEN["middlegame"], set_id="lichess-cburnett", library=library)
    read = recognize_board(page, "white", library, set_hint="lichess-cburnett")
    assert read is not None and read.piece_set == "lichess-cburnett" and read.placement == FEN["middlegame"]
    # Yanlış/egzotik ipucu: düşük güven → set yeniden aranır ve doğrusu bulunur.
    page = _page(FEN["middlegame"], set_id="chesscom-wood", library=library)
    read = recognize_board(page, "white", library, set_hint="lichess-cburnett")
    assert read is not None and read.piece_set == "chesscom-wood" and read.placement == FEN["middlegame"]


# ---- _is_valid_rows / _repair_grid / _infer_last_move birim testleri ---------


def _rows(placement: str) -> list[list[str]]:
    return placement_rows(placement)


def test_is_valid_rows_checks():
    assert _is_valid_rows(_rows(FEN["initial"])) is True
    assert _is_valid_rows(_rows(FEN["mate"])) is True
    # İki beyaz şah.
    two_kings = _rows(FEN["initial"])
    two_kings[7][3] = "K"  # d1'deki vezir yerine ikinci beyaz şah
    assert _is_valid_rows(two_kings) is False
    # Arka sırada piyon.
    pawn_back = _rows(FEN["initial"])
    pawn_back[0][0] = "P"
    assert _is_valid_rows(pawn_back) is False
    # Yan yana şahlar.
    adj_kings = _rows("8/8/8/8/8/8/8/8")
    adj_kings[4][4] = "K"
    adj_kings[4][5] = "k"
    assert _is_valid_rows(adj_kings) is False
    # 9 beyaz piyon.
    nine_pawns = _rows("8/8/8/8/PPPPPPPP/P7/K6k/8")
    assert _is_valid_rows(nine_pawns) is False


def _grid_from_codes(rows: list[list[str]]) -> list[list[SquareGuess]]:
    grid = []
    for row in rows:
        grow = []
        for code in row:
            if code == ".":
                cands = (("P", 0.05), (".", 0.0), ("N", -0.1))
            else:
                alt = "." if code in ("P", "p") else "Q"
                cands = ((code, 0.9), (alt, 0.20), ("R", 0.1))
            grow.append(SquareGuess(code=code, score=0.9 if code != "." else 0.05, candidates=cands))
        grid.append(grow)
    return grid


def test_repair_grid_fixes_back_rank_pawn():
    rows = _rows(FEN["endgame"])  # 8/5pk1/6p1/3R4/8/6P1/5PK1/8
    rows[0][0] = "P"  # a8'de piyon: geçersiz
    grid = _grid_from_codes(rows)
    # a8'deki yanlış piyonun adayları: önce P (0.6), sonra '.' (0.45), R (0.1)
    grid[0][0] = SquareGuess(code="P", score=0.6, candidates=(("P", 0.6), (".", 0.45), ("R", 0.1)))
    result = _repair_grid(grid)
    assert result is not None
    repaired_rows, repaired = result
    assert repaired is True
    assert repaired_rows[0][0] == "."
    assert _is_valid_rows(repaired_rows) is True
    assert compress_rows(repaired_rows) == FEN["endgame"]


def test_repair_grid_noop_for_valid_and_none_for_hopeless():
    valid_grid = _grid_from_codes(_rows(FEN["initial"]))
    result = _repair_grid(valid_grid)
    assert result is not None and result[1] is False and compress_rows(result[0]) == FEN["initial"]

    hopeless = _rows(FEN["initial"])
    hopeless[7][4] = "."  # beyaz şah tamamen kaybolmuş, alternatifi yok
    hopeless[0][4] = "."
    result = _repair_grid(_grid_from_codes(hopeless))
    assert result is None


def _flat_from_rows(rows: list[list[str]]) -> list[SquareGuess]:
    return [g for row in _grid_from_codes(rows) for g in row]


def test_rows_to_grid_and_codes_roundtrip():
    placement = FEN["italian"]
    white_flat = _flat_from_rows(_rows(placement))
    grid = _rows_to_grid(white_flat, "white")
    assert compress_rows(_grid_codes(grid)) == placement
    # Siyah yönünde görüntü sırası 180° döner: aynı tahta için ızgara,
    # hem satır hem sütun ters çevrilmiş görüntü tahminlerinden oluşur.
    black_flat = _flat_from_rows([row[::-1] for row in _rows(placement)[::-1]])
    flipped = _rows_to_grid(black_flat, "black")
    assert _grid_codes(flipped) == _rows(placement)
    # Yanlış yönle çözmek tahtayı 180° döndürür.
    assert _grid_codes(_rows_to_grid(black_flat, "white")) == [row[::-1] for row in _rows(placement)[::-1]]


def test_infer_last_move_edge_cases():
    # Vurgu yok / tek kare / iki kare de boş / iki kare de dolu → ipucu yok.
    guesses = _flat_from_rows(_rows(FEN["initial"]))
    assert _infer_last_move(guesses, [], "white") == (None, None)
    assert _infer_last_move(guesses, [(6, 4)], "white") == (None, None)
    # e2 (beyaz piyon, satır 6 sütun 4) ve e4 (boş, satır 4 sütun 4): sıra siyahta, ep e3
    assert _infer_last_move(guesses, [(6, 4), (4, 4)], "white") == ("b", "e3")
    # Sıra değişse de (argüman sırası) sonuç aynı olmalı.
    assert _infer_last_move(guesses, [(4, 4), (6, 4)], "white") == ("b", "e3")
    # İki kare de dolu (ör. kale üzerinden geçiş değil, geçersiz vurgu): ipucu yok.
    assert _infer_last_move(guesses, [(7, 0), (7, 1)], "white") == (None, None)
    # İki kare de boş: ipucu yok.
    assert _infer_last_move(guesses, [(4, 4), (5, 4)], "white") == (None, None)
    # Siyah yönünde aynı hamle: görüntü sırası 180° döner; e2 görüntü (1,3),
    # e4 görüntü (3,3).
    guesses_black = _flat_from_rows([row[::-1] for row in _rows(FEN["initial"])[::-1]])
    assert _infer_last_move(guesses_black, [(1, 3), (3, 3)], "black") == ("b", "e3")
    # Siyah piyon çift adımı: siyah oynadı → sıra beyazda.
    black_guesses = _flat_from_rows(_rows(AFTER_E4_E5))
    # e7→e5: e7 boş (1,4), e5 siyah piyon (3,4)
    assert _infer_last_move(black_guesses, [(1, 4), (3, 4)], "white") == ("w", "e6")
    # Normal (tek kare) piyon hamlesi en passant üretmez: e2→e3
    guesses_e3 = _flat_from_rows(_rows("rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR"))
    assert _infer_last_move(guesses_e3, [(6, 4), (5, 4)], "white") == ("b", None)


def test_board_read_piece_count():
    guesses = _grid_from_codes(_rows(FEN["italian"]))
    read = BoardRead(
        rect=BoardRect(0, 0, 640, 640),
        placement=FEN["italian"],
        orientation="white",
        piece_set="test",
        confidence=1.0,
        guesses=[g for row in guesses for g in row],
    )
    assert read.piece_count == sum(1 for ch in FEN["italian"] if ch.isalpha())
    assert read.highlights == [] and read.turn_hint is None and read.ep_hint is None and read.valid

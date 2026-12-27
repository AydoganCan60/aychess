from __future__ import annotations

import cv2
import numpy as np
import pytest
from synth import POSITIONS, THEMES, compose_page, degrade, render_board

from aychess.board_detect import (
    MIN_CHECKER_SCORE,
    MIN_COLOR_DIST,
    BoardRect,
    checker_score,
    detect_board,
    find_highlighted_squares,
    refine_rect,
)


def _placement(key: str) -> str:
    return POSITIONS[key].split()[0]


@pytest.mark.parametrize("theme", list(THEMES))
@pytest.mark.parametrize("size", [640, 800])
def test_detect_board_on_synthetic_page(library, theme, size):
    board = render_board(_placement("middlegame"), size=size, theme=theme, library=library)
    page = compose_page(board, position=(120, 90), canvas=(1400, 980))
    rect = detect_board(page)
    assert rect is not None
    assert (rect.x, rect.y, rect.w, rect.h) == (120, 90, size, size)
    score, dist = checker_score(page, rect)
    assert score >= MIN_CHECKER_SCORE and dist >= MIN_COLOR_DIST


@pytest.mark.parametrize("orientation", ["white", "black"])
def test_detect_board_any_orientation_and_position(library, orientation):
    board = render_board(
        _placement("italian"), size=720, theme="brown", orientation=orientation, library=library
    )
    page = compose_page(board, position=(430, 180), canvas=(1400, 980))
    rect = detect_board(page)
    assert rect == BoardRect(430, 180, 720, 720)


def test_detect_board_survives_mild_degradation(library):
    board = render_board(_placement("italian"), size=720, theme="green", library=library)
    page = degrade(compose_page(board, position=(200, 140)), blur=0.7, noise=3.0, seed=3)
    rect = detect_board(page)
    assert rect is not None
    assert abs(rect.x - 200) <= 2 and abs(rect.y - 140) <= 2
    assert abs(rect.w - 720) <= 2 and abs(rect.h - 720) <= 2


def test_detect_board_finds_nothing_on_non_board_images():
    page_without_board = compose_page(None, canvas=(1400, 980))
    assert detect_board(page_without_board) is None
    assert checker_score(page_without_board, BoardRect(100, 100, 500, 500))[0] < MIN_CHECKER_SCORE
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, (900, 1200, 3), dtype=np.uint8)
    assert detect_board(noise) is None
    assert detect_board(np.full((900, 1200, 3), 80, dtype=np.uint8)) is None
    assert detect_board(np.zeros((80, 80, 3), dtype=np.uint8)) is None
    assert detect_board(np.zeros((300, 300), dtype=np.uint8)) is None  # gri, 3 kanal değil
    assert detect_board(None) is None  # type: ignore[arg-type]


def test_checker_score_rejects_bushy_region_even_on_board_image(library):
    board = render_board(_placement("middlegame"), size=800, theme="green", library=library)
    page = compose_page(board, position=(120, 90), canvas=(1400, 980))
    score, dist = checker_score(page, BoardRect(0, 0, 200, 200))
    assert score < MIN_CHECKER_SCORE or dist < MIN_COLOR_DIST
    assert checker_score(page, BoardRect(1390, 970, 200, 200)) == (0.0, 0.0)  # görüntü dışı
    assert checker_score(page, BoardRect(120, 90, 20, 20)) == (0.0, 0.0)  # çok küçük


def test_refine_rect_snaps_to_true_edges(library):
    board = render_board(_placement("middlegame"), size=800, theme="green", library=library)
    page = compose_page(board, position=(120, 90), canvas=(1400, 980))
    for dx, dy in ((-3, 2), (2, -3), (0, 0), (3, 3), (-3, -3)):
        candidate = BoardRect(120 + dx, 90 + dy, 800, 800)
        refined = refine_rect(page, candidate)
        assert refined == BoardRect(120, 90, 800, 800)
    # Çok küçük aday (ızgara çizgileri çıkarılamaz) değiştirilmeden döner.
    tiny = BoardRect(10, 10, 20, 20)
    assert refine_rect(page, tiny) == tiny


def test_board_rect_helpers():
    rect = BoardRect(10, 20, 80, 80)
    assert rect.square_w == 10 and rect.square_h == 10
    assert rect.square_box(0, 0) == (10, 20, 20, 30)
    assert rect.square_box(7, 7) == (80, 90, 90, 100)
    assert rect.square_center(0, 0) == (15.0, 25.0)
    assert rect.shifted(5, -5) == BoardRect(15, 15, 80, 80)
    assert rect.scaled(2.0) == BoardRect(20, 40, 160, 160)
    assert rect.inside(100, 110) is True
    assert rect.inside(89, 110) is False
    assert rect.inside(90, 110) is True  # tam sınırda
    assert rect.inside(100, 110, margin=11) is False


def _squares_of(highlights: list[tuple[int, int]]) -> set[tuple[int, int]]:
    return set(highlights)


@pytest.mark.parametrize("theme", ["green", "brown", "blue", "wood"])
def test_highlights_for_same_color_bishop_move(library, theme):
    # f1 → c4 fil hamlesi: iki kare de aynı renktir (eski parite kontrolü bunu kaçırıyordu).
    board = render_board(
        _placement("italian"), size=720, theme=theme, library=library, highlights=("f1", "c4")
    )
    page = compose_page(board, position=(200, 140), canvas=(1400, 980))
    rect = detect_board(page)
    assert rect is not None
    assert _squares_of(find_highlighted_squares(page, rect)) == {(7, 5), (4, 2)}


def test_highlights_for_double_pawn_push_and_black_orientation(library):
    board = render_board(
        _placement("initial"), size=720, theme="green", library=library, highlights=("e2", "e4")
    )
    page = compose_page(board, position=(200, 140), canvas=(1400, 980))
    rect = detect_board(page)
    assert _squares_of(find_highlighted_squares(page, rect)) == {(6, 4), (4, 4)}

    # Siyah altta: tahta koordinatları görüntüde 180° döner.
    board = render_board(
        _placement("italian"),
        size=720,
        theme="green",
        orientation="black",
        library=library,
        highlights=("f1", "c4"),
    )
    page = compose_page(board, position=(200, 140), canvas=(1400, 980))
    rect = detect_board(page)
    # f1: tahta (satır 7, sütun 5) → görüntü (0, 2); c4: (4, 2) → (3, 5)
    assert _squares_of(find_highlighted_squares(page, rect)) == {(0, 2), (3, 5)}


def test_highlight_detection_ignores_single_selection_and_no_highlight(library):
    page = compose_page(
        render_board(_placement("initial"), size=720, library=library, highlights=("e2",)),
        position=(200, 140),
    )
    rect = detect_board(page)
    assert find_highlighted_squares(page, rect) == []  # tek kare = seçim, son hamle değil

    page = compose_page(render_board(_placement("italian"), size=720, library=library))
    rect = detect_board(page)
    assert find_highlighted_squares(page, rect) == []

    # Farklı taş setleriyle (leipzig, glass, pixel) vurgusuz tahtada yanlış pozitif yok.
    for set_id in ("lichess-leipzig", "chesscom-glass", "lichess-pixel", "chesscom-neo"):
        for pos in ("tactics", "middlegame"):
            board = render_board(_placement(pos), set_id=set_id, size=800, library=library)
            page = compose_page(board, position=(120, 90))
            rect = detect_board(page)
            assert find_highlighted_squares(page, rect) == [], (set_id, pos)


def test_real_chesscom_fixture_detection():
    img = cv2.cvtColor(cv2.imread("tests/fixtures/chesscom_board.png"), cv2.COLOR_BGR2RGB)
    rect = detect_board(img)
    assert rect == BoardRect(23, 27, 872, 872)
    # Gerçek ekran görüntüsünde son hamle vurgusu yok.
    assert find_highlighted_squares(img, rect) == []

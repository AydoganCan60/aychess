from __future__ import annotations

import cv2
import numpy as np
import pytest
from synth import POSITIONS, compose_page, render_board

from aychess.board_detect import BoardRect, detect_board
from aychess.pieces import (
    EMPTY_THRESHOLD,
    PIECE_CODES,
    TEMPLATE_SIZE,
    PieceLibrary,
    PieceSet,
    SquareGuess,
    classify_crops,
    compress_rows,
    extract_crops,
    guesses_to_rows,
    identify_set,
    load_rgba,
    placement_rows,
)

ALL_FEN = {
    "initial": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "italian": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
    "middlegame": "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1",
    "endgame": "8/5pk1/6p1/3R4/8/6P1/5PK1/8",
    "tactics": "r1b2rk1/pp2qppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1",
    "mate": "6k1/5ppp/8/8/8/8/5PPP/4R1K1",
}


def test_library_exposes_32_complete_sets():
    lib = PieceLibrary()
    ids = lib.set_ids()
    assert len(ids) == 32
    assert len(set(ids)) == 32
    for set_id in ids:
        files = lib.files(set_id)
        assert set(files) == set(PIECE_CODES), set_id
        assert all(path.is_file() for path in files.values())
    assert lib.has("chesscom-neo") and lib.has("lichess-cburnett")
    assert not lib.has("olmayan-set")


def test_library_empty_root_has_no_sets(tmp_path):
    lib = PieceLibrary(root=tmp_path)
    assert lib.set_ids() == []
    assert lib.has("chesscom-neo") is False
    with pytest.raises(KeyError):
        lib.get("chesscom-neo")


def test_load_rgba_svg_and_png(library):
    svgs = pngs = 0
    for set_id in library.set_ids():
        for code, path in library.files(set_id).items():
            if path.suffix.lower() == ".svg":
                svgs += 1
            else:
                pngs += 1
    assert svgs > 0 and pngs > 0
    # Her iki biçimden birer örnek yükle.
    for set_id in library.set_ids():
        files = library.files(set_id)
        for code, path in files.items():
            if path.suffix.lower() == ".png":
                img = load_rgba(path, TEMPLATE_SIZE)
                assert img.shape == (64, 64, 4) and img.dtype == np.uint8
                assert img[..., 3].max() > 0
                pngs = -1
                break
        if pngs == -1:
            break
    for set_id in library.set_ids():
        files = library.files(set_id)
        for code, path in files.items():
            if path.suffix.lower() == ".svg":
                img = load_rgba(path, TEMPLATE_SIZE)
                assert img.shape == (64, 64, 4) and img.dtype == np.uint8
                assert img[..., 3].max() > 0
                break
        else:
            continue
        break


def test_piece_set_rejects_bad_templates():
    tiny = np.zeros((64, 64, 4), dtype=np.uint8)
    with pytest.raises(ValueError):
        PieceSet("bozuk", {"P": tiny})  # maske boş
    half = np.zeros((32, 32, 4), dtype=np.uint8)
    half[..., 3] = 255
    with pytest.raises(ValueError):
        PieceSet("bozuk", {"P": half})  # yanlış boyut


def test_compress_and_expand_roundtrip():
    for fen in ALL_FEN.values():
        rows = placement_rows(fen)
        assert len(rows) == 8 and all(len(r) == 8 for r in rows)
        assert compress_rows(rows) == fen
    assert placement_rows("8/8/8/8/8/8/8/8") == [["."] * 8 for _ in range(8)]
    with pytest.raises(ValueError):
        placement_rows("8/8/8")
    with pytest.raises(ValueError):
        placement_rows("9/8/8/8/8/8/8/8")


def _guesses_from_rows(rows: list[list[str]]) -> list[SquareGuess]:
    out = []
    for row in rows:
        for code in row:
            cands = ((code, 0.9), ("Q", 0.0)) if code != "." else ((".", 0.0),)
            out.append(SquareGuess(code=code, score=0.9 if code != "." else 0.0, candidates=cands))
    return out


def test_guesses_to_rows_orientation():
    rows = placement_rows(ALL_FEN["italian"])
    guesses_white = _guesses_from_rows(rows)
    assert guesses_to_rows(guesses_white, "white") == rows
    # Siyah altta görüntü 180° döndürülmüş olur: aynı tahta için tahminler ters sırada.
    guesses_black = _guesses_from_rows([row[::-1] for row in rows[::-1]])
    assert guesses_to_rows(guesses_black, "black") == rows
    with pytest.raises(ValueError):
        guesses_to_rows(guesses_white, "yanlis")


def test_extract_crops_shape_and_content(library):
    board = render_board(ALL_FEN["italian"], size=640, theme="green", library=library)
    rect = detect_board(compose_page(board, position=(120, 90)))
    assert rect is not None
    crops = extract_crops(board, rect)
    assert crops.shape == (64, 64, 64, 3) and crops.dtype == np.uint8
    # İtalyan pozisyonunda a6 (satır 2, sütun 0) boş ve açık renkli bir karedir;
    # kırpmasının köşe pikselleri kare zemin rengine yakın olmalı.
    light = (235, 236, 208)
    assert np.abs(crops[2 * 8 + 0, 2, 2].astype(int) - np.array(light)).max() < 25


@pytest.mark.parametrize(
    "set_id",
    ["chesscom-neo", "chesscom-classic", "lichess-cburnett", "lichess-merida", "lichess-alpha", "chesscom-wood"],
)
def test_identify_set_and_classify_on_synthetic(library, set_id):
    placement = ALL_FEN["italian"]
    board = render_board(placement, set_id=set_id, size=720, theme="green", library=library)
    page = compose_page(board, position=(200, 140))
    rect = detect_board(page)
    crops = extract_crops(page, rect)
    best, fit, guesses = identify_set(library, crops)
    assert best == set_id
    assert fit > 0.40
    rows = guesses_to_rows(guesses, "white")
    assert compress_rows(rows) == placement
    # Boş kareler eşiğin altında, dolu kareler yüksek puanlı.
    expected = placement_rows(placement)
    for r in range(8):
        for c in range(8):
            g = guesses[r * 8 + c]
            if expected[r][c] == ".":
                assert g.code == "." and g.score < EMPTY_THRESHOLD
            else:
                assert g.code == expected[r][c] and g.score > 0.5
            assert len(g.candidates) == len(PIECE_CODES)
            scores = [s for _, s in g.candidates]
            assert scores == sorted(scores, reverse=True)
    # Aynı set ipucuyla tekrar sınıflandırma aynı sonucu verir.
    assert classify_crops(library.get(set_id), crops) == guesses


@pytest.mark.parametrize("set_id", ["chesscom-neo", "lichess-cburnett", "lichess-leipzig", "chesscom-glass"])
def test_own_set_classifies_every_square(library, set_id):
    for placement in (ALL_FEN["endgame"], ALL_FEN["mate"], ALL_FEN["tactics"]):
        board = render_board(placement, set_id=set_id, size=640, theme="brown", library=library)
        crops = extract_crops(board, BoardRect(0, 0, 640, 640))
        guesses = classify_crops(library.get(set_id), crops)
        assert compress_rows(guesses_to_rows(guesses, "white")) == placement


def test_identify_set_only_subset(library):
    board = render_board(ALL_FEN["italian"], set_id="lichess-pixel", size=640, theme="green", library=library)
    crops = extract_crops(board, BoardRect(0, 0, 640, 640))
    best, fit, guesses = identify_set(library, crops, only=["lichess-cburnett", "lichess-pixel"])
    assert best == "lichess-pixel" and fit > 0.40
    assert compress_rows(guesses_to_rows(guesses, "white")) == ALL_FEN["italian"]
    with pytest.raises(RuntimeError):
        identify_set(library, crops, only=[])


def test_real_chesscom_fixture_recognition():
    from aychess.recognizer import recognize_board

    img = cv2.cvtColor(cv2.imread("tests/fixtures/chesscom_board.png"), cv2.COLOR_BGR2RGB)
    result = recognize_board(img, "white")
    assert result is not None
    assert result.piece_set == "chesscom-neo"
    assert result.placement == ALL_FEN["initial"]
    assert result.valid and not result.repaired
    assert result.confidence > 0.85
    assert result.piece_count == 32
    assert result.highlights == [] and result.turn_hint is None and result.ep_hint is None
    # Set ipucu verilince de aynı sonuç (önbellek yolu).
    hinted = recognize_board(img, "white", set_hint="chesscom-neo")
    assert hinted is not None and hinted.placement == result.placement and hinted.piece_set == "chesscom-neo"

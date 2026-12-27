from __future__ import annotations

import chess
import pytest

from aychess.gamestate import (
    INITIAL_PLACEMENT,
    GameTracker,
    build_fen,
    choose_turn,
    guess_castling_rights,
    is_drag_transient,
    movers_between,
)

# Siyah şahı tehdit eden basit bir pozisyon: beyaz vezir h5 → e8 köşegeni
# açık (f7 ve g6 boş), dolayısıyla sıra siyahta olmalı.
CHECK_PLACEMENT = "rnbqkbnr/pppp2pp/8/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR"


def _push(tracker: GameTracker, board: chess.Board, uci: str, turn_hint=None):
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves, uci
    board.push(move)
    return tracker.update(board.board_fen(), turn_hint=turn_hint)


def test_initial_position_starts_tracked():
    tracker = GameTracker()
    update = tracker.update(INITIAL_PLACEMENT)
    assert update.fen == chess.STARTING_FEN
    assert update.turn == "w" and update.changed and update.tracking
    # Aynı yerleşim tekrar gelirse değişmedi bildirilir.
    again = tracker.update(INITIAL_PLACEMENT)
    assert again.changed is False and again.fen == update.fen


def test_tracks_full_opening_with_castling():
    tracker = GameTracker()
    tracker.update(INITIAL_PLACEMENT)
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "e1g1"):
        update = _push(tracker, board, uci)
        assert update.changed and update.tracking
        assert update.fen == board.fen()
        assert update.turn == ("w" if board.turn == chess.WHITE else "b")
    # Şah çekildikten sonra rok hakkı kalkmış olmalı.
    assert "K" not in update.fen.split()[2] and "Q" not in update.fen.split()[2]
    assert "kq" in update.fen.split()[2]


def test_en_passant_right_and_capture_are_tracked():
    tracker = GameTracker()
    tracker.update(INITIAL_PLACEMENT)
    board = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        update = _push(tracker, board, uci)
    assert update.fen.split()[3] == "d6"
    assert update.fen == board.fen()
    capture = _push(tracker, board, "e5d6")
    assert capture.fen == board.fen()
    assert capture.fen.split()[3] == "-"
    assert capture.fen.split()[0] == "rnbqkbnr/1pp1pppp/p2P4/8/8/8/PPPP1PPP/RNBQKBNR"


def test_promotion_is_tracked():
    placement = "8/P7/8/8/8/8/7k/K7"
    tracker = GameTracker()
    update = tracker.update(placement, turn_hint="w")
    assert update.turn == "w" and update.tracking
    board = chess.Board(build_fen(placement, "w"))
    update = _push(tracker, board, "a7a8q")
    assert update.fen.split()[0].startswith("Q7")
    assert update.fen == board.fen() or update.fen.startswith("Q7/8/8/8/8/8/7k/K7 b")


def test_undo_to_initial_resets_tracking():
    tracker = GameTracker()
    tracker.update(INITIAL_PLACEMENT)
    board = chess.Board()
    _push(tracker, board, "e2e4")
    _push(tracker, board, "e7e5")
    update = tracker.update(INITIAL_PLACEMENT)
    assert update.fen == chess.STARTING_FEN and update.tracking and update.changed


def test_drag_transient_is_ignored():
    tracker = GameTracker()
    tracker.update(INITIAL_PLACEMENT)
    board = chess.Board()
    _push(tracker, board, "e2e4")
    # Sürükleme sırasında siyah at tahtadan kalkmış gibi görünüyor.
    missing_knight = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/R1BQKBNR"
    assert tracker.update(missing_knight) is None
    # Durum değişmedi; normal hamle takibi devam eder.
    update = _push(tracker, board, "e7e5")
    assert update.fen == board.fen() and update.tracking


def test_fresh_position_with_turn_hint():
    tracker = GameTracker()
    update = tracker.update("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", turn_hint="b")
    assert update.turn == "b" and update.tracking
    assert update.fen.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq")


def test_move_without_hint_is_inferred_from_single_legal_mover():
    tracker = GameTracker()
    board = chess.Board()
    tracker.update(INITIAL_PLACEMENT)
    board.push_uci("e2e4")
    update = tracker.update(board.board_fen())
    assert update.turn == "b" and update.tracking
    assert update.fen == board.fen()


def test_fresh_position_without_hint_is_untracked_and_assumes_white():
    tracker = GameTracker()
    update = tracker.update("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR")
    assert update.turn == "w" and update.tracking is False
    # Vurgu ipucu gelince sıra düzelir ve takip başlar.
    fixed = tracker.update(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
        turn_hint="b",
    )
    assert fixed.turn == "b" and fixed.tracking is True and fixed.changed is True


def test_two_piece_change_without_tracking_uses_hint():
    tracker = GameTracker()
    # İlk okuma: ipucu yok → sıra 'w' varsayılır ama takip başlamaz.
    first = tracker.update("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R")
    assert first.turn == "w" and first.tracking is False
    # İki taş aynı anda değişmiş (takip yok): sıra vurgu ipucundan gelir.
    second = tracker.update(
        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
        turn_hint="b",
    )
    assert second.turn == "b" and second.tracking is True


def test_untracked_multi_change_falls_back_to_flip():
    tracker = GameTracker()
    tracker.update(INITIAL_PLACEMENT)
    # Takibi koparacak şekilde birkaç taşın yeri değişmiş.
    update = tracker.update("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", turn_hint=None)
    assert update.turn == "w"  # başlangıç konumu özel durumu
    tracker2 = GameTracker()
    tracker2.update("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R")  # takipsiz, w
    update = tracker2.update("4k3/8/8/8/8/8/8/4K3")  # tek hamleyle açıklanamaz
    assert update.turn == "b"  # sıra değişimi varsayımı
    assert update.tracking is False


def test_invalid_placement_returns_none():
    tracker = GameTracker()
    assert tracker.update("") is None
    assert tracker.update("8/8/8") is None


def test_guess_castling_rights():
    assert guess_castling_rights(INITIAL_PLACEMENT) == "KQkq"
    assert guess_castling_rights("4k3/8/8/8/8/8/8/4K3") == ""
    assert guess_castling_rights("r3k2r/8/8/8/8/8/8/R3K2R") == "KQkq"
    assert guess_castling_rights("r3k3/8/8/8/8/8/8/R3K2R") == "KQq"
    assert guess_castling_rights("bozuk") == ""


def test_build_fen_drops_illegal_en_passant_and_castling():
    # Bozuk en passant alanı atılır, FEN yine de geçerli kalır.
    fen = build_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", "b", ep="z9")
    assert fen.split()[3] == "-"
    chess.Board(fen)
    # Geçerli en passant korunur.
    fen = build_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR", "w", ep="d6")
    assert fen.split()[3] == "d6"
    chess.Board(fen)
    with pytest.raises(ValueError):
        build_fen("gecersiz")


def test_movers_between():
    board = chess.Board()
    after_e4 = None
    for mv in board.legal_moves:
        if mv.uci() == "e2e4":
            board.push(mv)
            after_e4 = board.board_fen()
            break
    assert after_e4 is not None
    assert movers_between(INITIAL_PLACEMENT, after_e4) == {"w"}
    # İki hamlelik fark tek hamleyle açıklanamaz.
    assert movers_between(INITIAL_PLACEMENT, "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR") == set()
    assert movers_between(INITIAL_PLACEMENT, INITIAL_PLACEMENT) == set()


def test_choose_turn_uses_check_consistency():
    # Siyah şah tehdit altında: sıra siyahta olmalı.
    assert choose_turn(CHECK_PLACEMENT, "w") == "b"
    assert choose_turn(CHECK_PLACEMENT, "b") == "b"
    # Sıra belirsiz/plausible ise tercih korunur.
    assert choose_turn(INITIAL_PLACEMENT, "w") == "w"
    assert choose_turn(INITIAL_PLACEMENT, "b") == "b"
    # Şah mat pozisyonu: mat edilen taraf (beyaz) sırada olmalı.
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR"
    assert choose_turn(mate, "b") == "w"


def test_is_drag_transient():
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"
    no_knight = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/R1BQKBNR"
    assert is_drag_transient(after_e4, no_knight) is True
    assert is_drag_transient(after_e4, after_e4) is False
    # Taş eklenmesi ya da iki taşın birden kaybolması sürükleme sayılmaz.
    assert is_drag_transient(after_e4, INITIAL_PLACEMENT) is False
    two_missing = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/R1BQKBN1"
    assert is_drag_transient(after_e4, two_missing) is False
    # Taş sayısı aynı kalan gerçek bir alış (piyon piyon alır) sürükleme değildir:
    # kalkan taş başka karede, alınan taş ise eksiktir → iki kare farklıdır.
    before_capture = "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR"
    after_capture = "rnbqkbnr/ppp1pppp/3P4/8/8/8/PPPP1PPP/RNBQKBNR"
    assert is_drag_transient(before_capture, after_capture) is False
    # Geçersiz yerleşimler sürükleme sayılmaz.
    assert is_drag_transient("bozuk", after_e4) is False

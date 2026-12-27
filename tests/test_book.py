from __future__ import annotations

import chess

from aychess.book import books_dir, list_books, load_book

SAMPLE = (
    "AyChessBook\r\n"
    "2026\r\n"
    "e2e4\r\n"
    "e2e4 e7e5\r\n"
    "e2e4 e7e5 g1f3\r\n"
    "d2d4 d7d5\r\n"
    "gecersiz satir bu\r\n"
    "e2e4 e7e5 z9z9\r\n"
)

AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
AFTER_E4E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"


def _write_book(tmp_path, monkeypatch, name="Test", content=SAMPLE):
    root = tmp_path / "Books"
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.book").write_text(content, encoding="utf-8")
    monkeypatch.setenv("AYCHESS_BOOKS", str(root))
    monkeypatch.setenv("AYCHESS_BOOK_CACHE", str(tmp_path / "cache"))
    return root


def test_books_dir_env_override(tmp_path, monkeypatch):
    _write_book(tmp_path, monkeypatch)
    assert books_dir() == tmp_path / "Books"


def test_list_books_sorted(tmp_path, monkeypatch):
    _write_book(tmp_path, monkeypatch, name="Basic")
    _write_book(tmp_path, monkeypatch, name="GM")
    assert list_books() == ["Basic", "GM"]


def test_book_lookup_and_invalid_lines(tmp_path, monkeypatch):
    _write_book(tmp_path, monkeypatch)
    book = load_book("Test")
    assert book is not None
    # Başlangıç: e2e4 ve d2d4 (geçersiz satırlar atlanır).
    assert book.move_for(chess.STARTING_FEN) in ("e2e4", "d2d4")
    # 1.e4 → siyah: yalnız e7e5.
    assert book.move_for(AFTER_E4) == "e7e5"
    # 1.e4 e5 → beyaz: yalnız g1f3.
    assert book.move_for(AFTER_E4E5) == "g1f3"
    # Kitapta olmayan / geçersiz pozisyonlar.
    assert book.move_for("8/8/8/8/8/8/8/K6k w - - 0 1") is None
    assert book.move_for("bozuk fen") is None


def test_book_cache_roundtrip(tmp_path, monkeypatch):
    _write_book(tmp_path, monkeypatch)
    first = load_book("Test")
    assert first is not None and len(first) > 0
    second = load_book("Test")  # önbellekten
    assert second is not None
    assert set(second.moves()) == set(first.moves())


def test_load_missing_book(tmp_path, monkeypatch):
    _write_book(tmp_path, monkeypatch)
    assert load_book("Yok") is None
    assert load_book("") is None

"""Açılış kitabı: ``Books/*.book`` dosyalarını okuyup pozisyona göre hamle verir.

Dosya biçimi::

    AyChessBook
    <meta satırı>
    <uci> <uci> ...      # başlangıç konumundan itibaren hamle dizisi

Her satır, başlangıç konumundan oynanan bir hamle dizisidir. Kitap bu satırları
çözerek ``(yerleşim, sıra) -> oynanabilecek hamleler`` sözlüğünü kurar. Böylece
herhangi bir pozisyonda kitabın önerdiği hamle(ler) bulunabilir.
"""

from __future__ import annotations

import lzma
import os
import pickle
import random
import re
from pathlib import Path

import chess

_UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
_Key = tuple[str, str]  # (board_fen, "w"|"b")


def books_dir() -> Path:
    """Kitap klasörü (``AYCHESS_BOOKS`` ile geçersiz kılınabilir)."""
    override = os.environ.get("AYCHESS_BOOKS")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "Books"


def list_books() -> list[str]:
    """Klasördeki ``*.book`` dosyalarının adlarını (uzantısız) sıralı döndürür."""
    root = books_dir()
    try:
        return sorted(p.stem for p in root.glob("*.book") if p.is_file())
    except OSError:
        return []


def _key(board: chess.Board) -> _Key:
    return board.board_fen(), "w" if board.turn == chess.WHITE else "b"


def _valid_lines(path: Path):
    """Geçerli UCI dizisi içeren satırları (tuple olarak) üretir."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    for raw in text.splitlines():
        tokens = raw.split()
        if tokens and all(_UCI_RE.match(tok) for tok in tokens):
            yield tuple(tokens)


class Book:
    """Çözülmüş açılış kitabı."""

    def __init__(self, moves: dict[_Key, list[str]], name: str = "", seed: int | None = None):
        self._moves = moves
        self.name = name
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._moves)

    def moves(self) -> dict[_Key, list[str]]:
        return self._moves

    @classmethod
    def from_moves(cls, moves: dict[_Key, list[str]], name: str = "", seed: int | None = None) -> "Book":
        return cls(moves, name=name, seed=seed)

    @classmethod
    def from_file(cls, path: Path | str, name: str | None = None) -> "Book":
        path = Path(path)
        moves: dict[_Key, list[str]] = {}
        # Satırları sıralayıp ortak önekleri yeniden kullanmak, her satırı
        # sıfırdan oynamaktan çok daha hızlıdır (özellikle büyük GM kitabında).
        lines = sorted(set(_valid_lines(path)))
        board = chess.Board()
        current: list[str] = []
        for line in lines:
            common = 0
            limit = min(len(current), len(line))
            while common < limit and current[common] == line[common]:
                common += 1
            while len(current) > common:
                board.pop()
                current.pop()
            for uci in line[common:]:
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    break
                key = _key(board)
                bucket = moves.setdefault(key, [])
                if uci not in bucket:
                    bucket.append(uci)
                board.push(move)
                current.append(uci)
        return cls(moves, name=name or path.stem)

    def move_for(self, fen: str) -> str | None:
        """Pozisyon kitaptaysa oynanabilecek bir hamle (UCI), yoksa None."""
        try:
            board = chess.Board(fen)
        except ValueError:
            return None
        candidates = self._moves.get(_key(board))
        if not candidates:
            return None
        legal = [uci for uci in candidates if chess.Move.from_uci(uci) in board.legal_moves]
        if not legal:
            return None
        return self._rng.choice(legal)


def cache_dir() -> Path:
    """Çözülmüş kitap önbelleğinin tutulduğu klasör."""
    override = os.environ.get("AYCHESS_BOOK_CACHE")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "aychess" / "books"


def _read_cache(path: Path, name: str) -> Book | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    cache = cache_dir() / f"{name}-{int(stat.st_mtime)}-{stat.st_size}.pkl.xz"
    if not cache.is_file():
        return None
    try:
        with lzma.open(cache, "rb") as fh:
            moves = pickle.load(fh)
    except (OSError, EOFError, ValueError, pickle.UnpicklingError):
        return None
    if not isinstance(moves, dict):
        return None
    return Book.from_moves(moves, name=name)


def _write_cache(path: Path, name: str, book: Book) -> None:
    try:
        stat = path.stat()
        target_dir = cache_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        for old in target_dir.glob(f"{name}-*.pkl.xz"):
            try:
                old.unlink()
            except OSError:
                pass
        tmp = target_dir / f".{name}.tmp"
        with lzma.open(tmp, "wb", preset=1) as fh:
            pickle.dump(book.moves(), fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(target_dir / f"{name}-{int(stat.st_mtime)}-{stat.st_size}.pkl.xz")
    except OSError:
        pass


def load_book(name: str, *, use_cache: bool = True) -> Book | None:
    """Ada göre kitabı yükler; dosya yoksa/bozuksa None.

    İlk yükleme (ayrıştırma) yavaş olabilir; sonuç ``cache_dir()`` altına
    kaydedilir, sonraki yüklemeler hızlıdır.
    """
    if not name:
        return None
    path = books_dir() / f"{name}.book"
    if not path.is_file():
        return None
    if use_cache:
        cached = _read_cache(path, name)
        if cached is not None:
            return cached
    try:
        book = Book.from_file(path, name=name)
    except OSError:
        return None
    if use_cache:
        _write_cache(path, name, book)
    return book

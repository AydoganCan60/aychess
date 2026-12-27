"""Tahta okumalarını tutarlı oyun durumuna çevirir (FEN, sıra, haklar).

Ekran görüntüsünden yalnızca taş yerleşimi ve (varsa) son hamle vurgusu
okunur. Sıra, hamle geçişleri ve vurgu ipuçlarıyla belirlenir; oyun
başlangıç konumundaysa ya da sıra bir kez kesinleştiyse sonraki hamleler
legal hamle karşılaştırmasıyla birebir takip edilir (rok hakkı, en passant
ve alınan taşlar dahil).
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

INITIAL_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


@dataclass(frozen=True)
class PositionUpdate:
    """Tracker güncellemesinin sonucu."""

    fen: str
    turn: str  # "w" ya da "b"
    changed: bool  # analiz edilecek FEN önceki duruma göre değişti mi
    tracking: bool  # sıra/hamleler kesin takip ediliyor mu (yoksa tahmin mi)


def guess_castling_rights(placement: str) -> str:
    """Şah ve kaleler başlangıç karelerindeyse rok hakkı var sayar."""
    try:
        board = chess.BaseBoard(placement)
    except ValueError:
        return ""
    rights = ""
    wm = {"K": chess.Piece.from_symbol("K"), "R": chess.Piece.from_symbol("R")}
    bm = {"k": chess.Piece.from_symbol("k"), "r": chess.Piece.from_symbol("r")}
    if board.piece_at(chess.E1) == wm["K"]:
        if board.piece_at(chess.H1) == wm["R"]:
            rights += "K"
        if board.piece_at(chess.A1) == wm["R"]:
            rights += "Q"
    if board.piece_at(chess.E8) == bm["k"]:
        if board.piece_at(chess.H8) == bm["r"]:
            rights += "k"
        if board.piece_at(chess.A8) == bm["r"]:
            rights += "q"
    return rights


def build_fen(placement: str, turn: str = "w", ep: str | None = None, castling: str | None = None) -> str:
    """Yerleşimden güvenli bir FEN üretir; geçersiz en passant/rok alanlarını atar."""
    if castling is None:
        castling = guess_castling_rights(placement)
    ep_part = ep or "-"
    candidates = [f"{placement} {turn} {castling or '-'} {ep_part} 0 1"]
    if ep_part != "-":
        candidates.append(f"{placement} {turn} {castling or '-'} - 0 1")
    if castling:
        candidates.append(f"{placement} {turn} - - 0 1")
        candidates.append(f"{placement} {turn} - {ep_part} 0 1")
    for fen in candidates:
        try:
            chess.Board(fen)
        except ValueError:
            continue
        return fen
    raise ValueError(f"geçersiz yerleşim: {placement}")


def movers_between(prev_placement: str, new_placement: str) -> set[str]:
    """İki yerleşim arasındaki farkı legal hamleyle açıklayabilen taraflar."""
    movers: set[str] = set()
    rights = guess_castling_rights(prev_placement) or "-"
    for color, turn in ((chess.WHITE, "w"), (chess.BLACK, "b")):
        try:
            board = chess.Board(f"{prev_placement} {turn} {rights} - 0 1")
        except ValueError:
            continue
        for move in board.legal_moves:
            board.push(move)
            same = board.board_fen() == new_placement
            board.pop()
            if same:
                movers.add(turn)
                break
    return movers


def _turn_plausible(placement: str, turn: str, ep: str | None) -> bool:
    """Sırası olmayan taraf (az önce hamle yapan) şahta değilse tutarlıdır."""
    try:
        board = chess.Board(build_fen(placement, turn, ep=ep))
    except ValueError:
        return False
    them = board.turn ^ 1
    king_sq = board.king(them)
    if king_sq is None:
        return True
    return not board.is_attacked_by(board.turn, king_sq)


def choose_turn(placement: str, preferred: str | None, ep: str | None = None) -> str:
    """Verilen sıra tercihini satranç tutarlılığıyla doğrular; gerekirse ters çevirir."""
    base = preferred or "w"
    other = "b" if base == "w" else "w"
    base_ok = _turn_plausible(placement, base, ep)
    other_ok = _turn_plausible(placement, other, ep)
    if base_ok:
        return base
    if other_ok:
        return other
    return base


def _expand_placement(placement: str) -> list[str] | None:
    """Yerleşimi 64 karelik düz listeye açar (satır 0 = 8. sıra); geçersizse None."""
    ranks = placement.split("/")
    if len(ranks) != 8:
        return None
    cells: list[str] = []
    for rank in ranks:
        row: list[str] = []
        for ch in rank:
            if ch in "12345678":
                row.extend(["."] * int(ch))
            elif ch.isalpha():
                row.append(ch)
            else:
                return None
        if len(row) != 8:
            return None
        cells.extend(row)
    return cells


def is_drag_transient(prev_placement: str, new_placement: str) -> bool:
    """Taş sürüklenirken görülen, tek taşın eksildiği ara durumlar.

    Ölçüt yalnızca taş sayısı değil, kare kare karşılaştırmadır: yeni
    yerleşim, öncekinin tamamen aynısı olmalı ve yalnızca tek bir karede
    taş kalkmış olmalıdır. Böylece gerçek bir alış (ör. piyonun piyon alması)
    taş sayısı aynı değişse bile sürükleme sanılmaz.
    """
    before = _expand_placement(prev_placement)
    after = _expand_placement(new_placement)
    if before is None or after is None:
        return False
    diff = [i for i in range(64) if before[i] != after[i]]
    return len(diff) == 1 and before[diff[0]] != "." and after[diff[0]] == "."


class GameTracker:
    """Ardışık tahta okumalarından FEN ve sıra bilgisini yönetir."""

    def __init__(self) -> None:
        self._fen: str | None = None
        self._placement: str | None = None
        self._turn: str = "w"
        self._tracking = False
        self._board: chess.Board | None = None
        self._last_update: PositionUpdate | None = None

    def reset(self) -> None:
        self.__init__()

    @property
    def current(self) -> PositionUpdate | None:
        return self._last_update

    def _set_state(self, fen: str, tracking: bool) -> PositionUpdate:
        board = chess.Board(fen)
        self._fen = fen
        self._placement = board.board_fen()
        self._turn = "w" if board.turn == chess.WHITE else "b"
        self._tracking = tracking
        self._board = board if tracking else None
        prev = self._last_update
        changed = prev is None or prev.fen != fen
        self._last_update = PositionUpdate(fen=fen, turn=self._turn, changed=changed, tracking=tracking)
        return self._last_update

    def _fresh_state(self, placement: str, turn_hint: str | None, ep_hint: str | None) -> PositionUpdate:
        """Takip yokken (ilk okuma, ara veri, geri alma vb.) durumu kurar."""
        if placement == INITIAL_PLACEMENT:
            return self._set_state(chess.STARTING_FEN, tracking=True)
        turn = choose_turn(placement, turn_hint or "w", ep_hint)
        fen = build_fen(placement, turn, ep=ep_hint)
        # Vurgu ipucu sırayı kesinleştiriyorsa buradan itibaren takip edilebilir.
        return self._set_state(fen, tracking=turn_hint is not None)

    def update(self, placement: str, turn_hint: str | None = None, ep_hint: str | None = None) -> PositionUpdate | None:
        """Yeni okumayı işler; yok sayılması gereken ara karelerde None döner."""
        if not placement or len(placement.split("/")) != 8:
            return None

        # İlk okuma.
        if self._placement is None or self._fen is None:
            return self._fresh_state(placement, turn_hint, ep_hint)

        # Tahta değişmedi.
        if placement == self._placement:
            if not self._tracking and turn_hint and turn_hint != self._turn:
                # Sıra tahmini yanlıştı, vurgu ipucu düzeltti.
                return self._fresh_state(placement, turn_hint, ep_hint)
            assert self._last_update is not None
            return PositionUpdate(
                fen=self._last_update.fen,
                turn=self._last_update.turn,
                changed=False,
                tracking=self._last_update.tracking,
            )

        # Taş sürükleme sırasındaki geçici eksik taş görüntüsü.
        if is_drag_transient(self._placement, placement):
            return None

        prev_placement = self._placement

        # Kesin takip: sırası gelen tarafın legal hamlelerinden biri olmalı.
        if self._board is not None and self._tracking:
            board = self._board.copy(stack=False)
            for move in board.legal_moves:
                board.push(move)
                if board.board_fen() == placement:
                    fen = board.fen()
                    self._board = board
                    self._fen = fen
                    self._placement = placement
                    self._turn = "w" if board.turn == chess.WHITE else "b"
                    self._last_update = PositionUpdate(fen=fen, turn=self._turn, changed=True, tracking=True)
                    return self._last_update
                board.pop()
            # Takip koptu (geri alma, yeni oyun, animasyon vb.): aşağıda yeniden kur.

        # Yeni oyun / başlangıç konumuna dönüş.
        if placement == INITIAL_PLACEMENT:
            return self._fresh_state(placement, turn_hint, ep_hint)

        # Takip yok: sırayı önce legal hamle karşılaştırmasından, o yoksa
        # vurgu ipucundan, o da yoksa sıra değişimi varsayımından bul.
        movers = movers_between(prev_placement, placement)
        single_mover = len(movers) == 1
        if single_mover:
            turn = "b" if next(iter(movers)) == "w" else "w"
        elif turn_hint is not None:
            turn = turn_hint
        else:
            turn = "b" if self._turn == "w" else "w"
        turn = choose_turn(placement, turn, ep_hint)

        fen = build_fen(placement, turn, ep=ep_hint)
        # Sıra tek olası hamleyle ya da vurgu ipucuyla belirlendiyse takip edilebilir.
        reliable = single_mover or turn_hint is not None
        return self._set_state(fen, tracking=reliable)

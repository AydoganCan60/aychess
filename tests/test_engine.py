from __future__ import annotations

import os
import signal
import threading
import time

import chess
import pytest

from aychess.engine import Analysis, EngineService, Line, _Request, analyze_sync

INITIAL = chess.STARTING_FEN
MATE_IN_1 = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"
BLACK_UP_ROOK = "4k3/8/8/8/8/8/8/r3K3 w - - 0 1"
FOOLS_MATE = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


def test_line_score_text_and_properties():
    line = Line(rank=1, score_cp=35, mate=None, depth=18, uci_pv=("e2e4", "e7e5"), san_pv=("e4", "e5"))
    assert line.score_text == "+0.35"
    assert line.first_uci == "e2e4" and line.first_san == "e4"
    assert line.pv_text == "e4 e5"
    assert Line(1, -120, None, 10, (), ()).score_text == "-1.20"
    assert Line(1, 0, None, 10, (), ()).score_text == "+0.00"
    assert Line(1, -3, None, 10, (), ()).score_text == "-0.03"
    assert Line(1, None, 3, 10, (), ()).score_text == "#3"
    assert Line(1, None, -2, 10, (), ()).score_text == "#-2"
    assert Line(1, None, None, 10, (), ()).score_text == "0.00"
    assert Line(1, None, None, 10, (), ()).first_uci == ""


def test_analysis_best():
    line = Line(rank=1, score_cp=10, mate=None, depth=5, uci_pv=("a2a3",), san_pv=("a3",))
    assert Analysis(fen=INITIAL, seq=1, lines=(line,)).best is line
    assert Analysis(fen=INITIAL, seq=1).best is None


def test_sync_initial_multipv(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    analysis = analyze_sync(stockfish_path, INITIAL, depth=12, movetime_ms=3000, multipv=3)
    assert analysis.final is True and analysis.error is None
    assert len(analysis.lines) == 3
    assert [ln.rank for ln in analysis.lines] == [1, 2, 3]
    board = chess.Board(INITIAL)
    assert analysis.depth >= 12
    for ln in analysis.lines:
        assert ln.depth >= 10
        assert ln.score_cp is not None and abs(ln.score_cp) < 150
        move = chess.Move.from_uci(ln.first_uci)
        assert move in board.legal_moves
        assert ln.san_pv[0] == board.san(move)
        # SAN varyasyonu tahtada yasal olmalı.
        temp = board.copy()
        for san in ln.san_pv:
            temp.push_san(san)
    # En iyi satırın puanı diğerlerinden düşük olmamalı (beyaz bakışı).
    scores = [ln.score_cp for ln in analysis.lines]
    assert scores[0] >= scores[1] >= scores[2]


def test_sync_finds_mate_in_one(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    analysis = analyze_sync(stockfish_path, MATE_IN_1, depth=18, movetime_ms=2000, multipv=1)
    assert analysis.error is None and analysis.final
    best = analysis.best
    assert best is not None
    assert best.mate == 1 and best.score_text == "#1"
    assert best.first_uci == "e1e8" and best.san_pv[0] == "Re8#"


def test_score_is_from_white_perspective(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    analysis = analyze_sync(stockfish_path, BLACK_UP_ROOK, depth=10, movetime_ms=1200, multipv=1)
    assert analysis.error is None and analysis.best is not None
    # Siyah kale fazlası: beyaz bakışından puan kuvvetle negatif olmalı.
    best = analysis.best
    assert (best.score_cp is not None and best.score_cp < -300) or (best.mate is not None and best.mate < 0)


def test_game_over_position_is_not_sent_to_engine(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    t0 = time.perf_counter()
    analysis = analyze_sync(stockfish_path, FOOLS_MATE, depth=10, movetime_ms=500, multipv=2)
    assert analysis.final is True and analysis.error is None and analysis.lines == ()
    assert time.perf_counter() - t0 < 2.0


def test_invalid_fen_reports_error(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    analysis = analyze_sync(stockfish_path, "bu bir fen degil", depth=5, movetime_ms=200, multipv=1)
    assert analysis.final is True
    assert analysis.error is not None and "geçersiz FEN" in analysis.error


def test_missing_engine_reports_error():
    analysis = analyze_sync("/nonexistent/stockfish-yok", INITIAL, depth=5, movetime_ms=200, multipv=1, timeout=5)
    assert analysis.final is True
    assert analysis.error is not None and "Stockfish başlatılamadı" in analysis.error


def test_new_request_supersedes_running_analysis(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    events: list[tuple[str, int, bool, int]] = []
    lock = threading.Lock()
    second_done = threading.Event()

    def cb1(update: Analysis) -> None:
        with lock:
            events.append(("old", update.seq, update.final, update.depth))

    def cb2(update: Analysis) -> None:
        with lock:
            events.append(("new", update.seq, update.final, update.depth))
        if update.final:
            second_done.set()

    service = EngineService(stockfish_path, threads=1, hash_mb=32)
    service.start()
    try:
        s1 = service.submit(INITIAL, depth=30, movetime_ms=5000, multipv=1, callback=cb1)
        time.sleep(0.4)
        t0 = time.perf_counter()
        s2 = service.submit(BLACK_UP_ROOK, depth=10, movetime_ms=1500, multipv=2, callback=cb2)
        assert s2 == s1 + 1
        assert second_done.wait(8.0), "ikinci istek zamanında bitmedi"
        assert time.perf_counter() - t0 < 6.0
        time.sleep(0.2)  # gecikmiş eski callback gelirse yakala
    finally:
        service.close(timeout=3.0)
    assert not service._thread or not service._thread.is_alive()
    with lock:
        old_finals = [e for e in events if e[0] == "old" and e[2]]
        new_finals = [e for e in events if e[0] == "new" and e[2]]
    assert old_finals == []  # eski istek iptal edildi, nihai sonuç üretmedi
    assert len(new_finals) == 1 and new_finals[0][1] == s2
    assert all(e[1] == s1 for e in events if e[0] == "old")


def test_requeue_after_death_rules():
    """Motor ölümünde istek yalnızca bir kez ve yalnızca güncelken yeniden denenir."""
    service = EngineService("/nonexistent/stockfish", threads=1, hash_mb=16)

    def cb(_u: Analysis) -> None:
        pass

    req = _Request(seq=1, fen=INITIAL, depth=1, movetime_ms=1, multipv=1, callback=cb)
    assert service._requeue_after_death(req) is True
    assert service._pending is req and req.retries == 1
    # Aynı istek ikinci kez yeniden denenmez (sonsuz döngü olmaz).
    service._pending = None
    assert service._requeue_after_death(req) is False
    # Daha yeni bir istek bekliyorsa eskisi yeniden denenmez.
    newer = _Request(seq=2, fen=INITIAL, depth=1, movetime_ms=1, multipv=1, callback=cb)
    service._pending = newer
    assert service._requeue_after_death(req) is False


def test_engine_death_is_retried_with_fresh_engine(stockfish_path):
    """Stockfish süreci analiz ortasında ölürse taze motorla sessizce toparlanır."""
    if not stockfish_path:
        pytest.skip("stockfish yok")
    done = threading.Event()
    seen: list[Analysis] = []
    lock = threading.Lock()

    def cb(update: Analysis) -> None:
        with lock:
            seen.append(update)
        if update.final:
            done.set()

    service = EngineService(stockfish_path, threads=1, hash_mb=16)
    service.start()
    try:
        service.submit(INITIAL, depth=40, movetime_ms=1500, multipv=1, callback=cb)
        time.sleep(0.5)
        engine = service._engine
        pid = engine.transport.get_pid() if engine is not None else None
        assert pid, "ilk motor başlatılamadı"
        os.kill(pid, signal.SIGKILL)
        assert done.wait(15.0), "motor ölümünden sonra analiz toparlanmadı"
        with lock:
            assert all(u.error is None for u in seen)
            assert seen[-1].final and seen[-1].lines
        assert service._engine is not None and service._engine is not engine
    finally:
        service.close(timeout=3.0)


def test_close_is_safe_and_idempotent(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    service = EngineService(stockfish_path, threads=1, hash_mb=16)
    service.start()
    service.submit(INITIAL, depth=40, movetime_ms=5000, multipv=1, callback=lambda _u: None)
    time.sleep(0.3)
    t0 = time.perf_counter()
    service.close(timeout=3.0)
    service.close(timeout=1.0)
    assert time.perf_counter() - t0 < 3.5
    # Kapatma sonrası yeni istek alsa bile motor yeniden başlamaz (iş parçacığı yok).
    service.submit(INITIAL, depth=5, movetime_ms=100, multipv=1, callback=lambda _u: None)
    time.sleep(0.1)
    assert service._thread is None


def test_callback_exception_does_not_kill_service(stockfish_path):
    if not stockfish_path:
        pytest.skip("stockfish yok")
    done = threading.Event()
    seen: list[Analysis] = []

    def bad_cb(update: Analysis) -> None:
        if not update.final:
            raise RuntimeError("arayüz hatası")
        seen.append(update)
        done.set()

    service = EngineService(stockfish_path, threads=1, hash_mb=16)
    service.start()
    try:
        # İlk mesajda hata fırlatan callback yerine ikinci bir callback kullanılıyor:
        # servis aynı callback'i çağırmaya devam eder, final yine ulaşır.
        service.submit(MATE_IN_1, depth=8, movetime_ms=800, multipv=1, callback=bad_cb)
        assert done.wait(8.0)
        assert seen and seen[-1].final and not seen[-1].error
    finally:
        service.close(timeout=3.0)

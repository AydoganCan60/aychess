from __future__ import annotations

import threading
import time

import pytest
from synth import POSITIONS, compose_page, render_board

from aychess import scanner as scanner_mod
from aychess import wininfo
from aychess.board_detect import BoardRect
from aychess.capture import Capture
from aychess.config import Config
from aychess.recognizer import BoardRead
from aychess.scanner import ScanWorker
from aychess.wininfo import WindowInfo

FEN = {k: v.split()[0] for k, v in POSITIONS.items()}
AFTER_NF6 = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"


class Collector:
    """Worker callback'lerini iş parçacığı güvenli biçimde toplar."""

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.payloads: list = []
        self.statuses: list[tuple[str, str]] = []
        self.lost: list[str] = []

    def result(self, payload) -> None:
        with self.cond:
            self.payloads.append(payload)
            self.cond.notify_all()

    def status(self, text: str, kind: str) -> None:
        with self.cond:
            self.statuses.append((text, kind))
            self.cond.notify_all()

    def board_lost(self, reason: str) -> None:
        with self.cond:
            self.lost.append(reason)
            self.cond.notify_all()

    def wait_payload(self, predicate, timeout: float = 12.0):
        deadline = time.time() + timeout
        with self.cond:
            while True:
                for payload in self.payloads:
                    if predicate(payload):
                        return payload
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self.cond.wait(remaining)


def _page(placement: str, highlights=(), library=None):
    board = render_board(placement, set_id="lichess-cburnett", size=720, theme="green", highlights=highlights, library=library)
    return compose_page(board, position=(200, 140), canvas=(1400, 980))


def _install_window_mocks(monkeypatch, page_holder: dict, win: WindowInfo):
    calls = {"window": 0, "workspace": 0}

    def fake_capture_window(wid: str):
        assert wid == win.id
        calls["window"] += 1
        return Capture(rgb=page_holder["page"].copy(), scale=1.0, backend="kwinshot")

    def fake_window_info(wid: str, title: bool = True, class_name: bool = True):
        return WindowInfo(id=wid, title="", class_name="", x=win.x, y=win.y, width=win.width, height=win.height)

    def forbidden_workspace():
        calls["workspace"] += 1
        raise AssertionError("pencere modunda tüm ekran yakalanmamalı")

    monkeypatch.setattr(scanner_mod, "capture_window", fake_capture_window)
    monkeypatch.setattr(scanner_mod, "window_info", fake_window_info)
    monkeypatch.setattr(scanner_mod, "capture_workspace_with_fallback", forbidden_workspace)
    monkeypatch.setattr(wininfo, "browser_windows", lambda *a, **k: [win])
    return calls


def test_window_mode_scans_and_maps_board_to_desktop(library, monkeypatch):
    page = _page(FEN["middlegame"], library=library)
    win = WindowInfo(id="{test-win}", title="Test", class_name="firefox", x=100.0, y=50.0, width=1400.0, height=980.0)
    holder = {"page": page}
    calls = _install_window_mocks(monkeypatch, holder, win)
    cfg = Config(capture_mode="window", scan_interval_ms=150, orientation="white")
    col = Collector()
    worker = ScanWorker(cfg, library, emit_result=col.result, emit_status=col.status, emit_board_lost=col.board_lost)
    worker.start()
    try:
        payload = col.wait_payload(lambda p: True)
        assert payload is not None, f"sonuç gelmedi; durumlar: {col.statuses}"
        # İkinci bir tarama da sorunsuz gelsin.
        first_count = len(col.payloads)
        deadline = time.time() + 5.0
        while len(col.payloads) <= first_count and time.time() < deadline:
            time.sleep(0.05)
    finally:
        worker.stop()
        worker.join(3.0)
    assert not worker.is_alive()
    assert calls["workspace"] == 0 and calls["window"] >= 1
    assert payload.read.placement == FEN["middlegame"] and payload.read.valid
    assert payload.read.piece_set == "lichess-cburnett"
    assert payload.source == "window"
    assert payload.window is not None and payload.window.id == win.id and payload.window.class_name == "firefox"
    # Tahta sayfada (200,140) boyut 720; pencere masaüstünde (100,50) → (300,190,720,720)
    assert payload.desktop_rect == pytest.approx((300.0, 190.0, 720.0, 720.0))
    assert payload.image.shape == page.shape
    assert payload.update.fen.startswith(FEN["middlegame"] + " w")
    assert payload.update.tracking is False  # ilk okuma, ipucu yok
    assert payload.elapsed_ms > 0
    assert any("pencere" in text for text, _ in col.statuses) or col.statuses == []
    assert not any(kind == "error" for _, kind in col.statuses), col.statuses
    assert len(col.payloads) > first_count  # tarama döngüsü devam ediyor


def test_window_mode_follows_moves_with_tracker(library, monkeypatch):
    # 3.Bc4 sonrası (vurgulu) → sıra siyahta; ardından 3...Nf6 (vurgusuz) → legal takip.
    win = WindowInfo(id="{test-win}", title="Test", class_name="firefox", x=100.0, y=50.0, width=1400.0, height=980.0)
    holder = {"page": _page(FEN["italian"], highlights=("f1", "c4"), library=library)}
    calls = _install_window_mocks(monkeypatch, holder, win)
    cfg = Config(capture_mode="window", scan_interval_ms=150, orientation="white")
    col = Collector()
    worker = ScanWorker(cfg, library, emit_result=col.result, emit_status=col.status, emit_board_lost=col.board_lost)
    worker.start()
    try:
        first = col.wait_payload(lambda p: p.read.placement == FEN["italian"])
        assert first is not None, col.statuses
        assert first.update.turn == "b" and first.update.tracking is True
        assert first.update.fen == (
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 1"
        )
        # Tahta bir sonraki hamleye geçer (Nf6): vurgu yok, sıra legal takiple bulunur.
        holder["page"] = _page(AFTER_NF6, library=library)
        second = col.wait_payload(lambda p: p.read.placement == AFTER_NF6)
        assert second is not None, col.statuses
        assert second.update.turn == "w" and second.update.tracking is True
        assert second.update.changed is True
        assert second.update.fen == AFTER_NF6 + " w KQkq - 1 2" or second.update.fen.startswith(AFTER_NF6 + " w KQkq - ")
    finally:
        worker.stop()
        worker.join(3.0)
    assert not worker.is_alive()
    assert calls["workspace"] == 0
    assert not any(kind == "error" for _, kind in col.statuses), col.statuses


def test_workspace_mode_uses_hooks_and_scales(library, monkeypatch):
    page = _page(FEN["italian"], library=library)
    events: list[str] = []

    def fake_workspace():
        events.append("capture")
        return Capture(rgb=page.copy(), scale=1.0, backend="kwinshot")

    def forbidden_window(wid):
        raise AssertionError("workspace modunda pencere yakalanmamalı")

    monkeypatch.setattr(scanner_mod, "capture_workspace_with_fallback", fake_workspace)
    monkeypatch.setattr(scanner_mod, "capture_window", forbidden_window)
    cfg = Config(capture_mode="workspace", scan_interval_ms=150, orientation="white")
    col = Collector()
    worker = ScanWorker(
        cfg,
        library,
        emit_result=col.result,
        emit_status=col.status,
        emit_board_lost=col.board_lost,
        before_workspace=lambda: events.append("before"),
        after_workspace=lambda: events.append("after"),
        desktop_union=lambda: (0.0, 0.0, 1400.0, 980.0),
    )
    worker.start()
    try:
        payload = col.wait_payload(lambda p: True)
    finally:
        worker.stop()
        worker.join(3.0)
    assert payload is not None, col.statuses
    assert payload.source == "workspace" and payload.window is None
    assert payload.desktop_rect == pytest.approx((200.0, 140.0, 720.0, 720.0))
    assert payload.read.placement == FEN["italian"]
    assert events[:3] == ["before", "capture", "after"]
    assert events.count("before") == events.count("after") == events.count("capture") >= 1
    assert not any(kind == "error" for _, kind in col.statuses), col.statuses


def test_workspace_rect_scaling_for_hidpi_union(library):
    worker = ScanWorker(
        Config(capture_mode="workspace"),
        library,
        emit_result=lambda p: None,
        emit_status=lambda t, k: None,
        emit_board_lost=lambda r: None,
        desktop_union=lambda: (0.0, 0.0, 2800.0, 1960.0),
    )
    rect = worker._map_workspace_rect(BoardRect(200, 140, 720, 720), (980, 1400, 3))
    assert rect == pytest.approx((400.0, 280.0, 1440.0, 1440.0))
    # Pencere modu ölçeği: pencere görüntüden farklı boyutta olabilir.
    win = WindowInfo(id="{w}", title="", class_name="", x=10.0, y=20.0, width=700.0, height=490.0)
    mapped = worker._map_window_rect(win, BoardRect(200, 140, 720, 720), (980, 1400, 3))
    assert mapped == pytest.approx((110.0, 90.0, 360.0, 360.0))


def _fake_read(placement: str, turn_hint=None, ep_hint=None) -> BoardRead:
    return BoardRead(
        rect=BoardRect(0, 0, 640, 640),
        placement=placement,
        orientation="white",
        piece_set="test",
        confidence=0.9,
        guesses=[],
        turn_hint=turn_hint,
        ep_hint=ep_hint,
    )


def _make_worker(library, col=None):
    col = col or Collector()
    worker = ScanWorker(
        Config(scan_interval_ms=150),
        library,
        emit_result=col.result,
        emit_status=col.status,
        emit_board_lost=col.board_lost,
    )
    return worker, col


def test_confirm_requires_two_consecutive_new_reads(library):
    worker, _ = _make_worker(library)
    a = FEN["italian"]
    b = AFTER_NF6
    c = FEN["middlegame"]
    # Takip henüz kurulmamış: ilk okuma hemen kabul edilir.
    assert worker._confirm(_fake_read(a)) is True
    worker.tracker.update(a, turn_hint="b")
    worker._confirmed_placement = a
    # Aynı yerleşim her zaman kabul.
    assert worker._confirm(_fake_read(a)) is True
    # Yeni yerleşim ilk okumada bekletilir, ikincide kabul edilir.
    assert worker._confirm(_fake_read(b)) is False
    assert worker._confirm(_fake_read(b)) is True
    worker._confirmed_placement = b
    # Onaylanmış yerleşime tekrar dönmek (ör. hamle geri alındı) hemen kabul edilir.
    assert worker._confirm(_fake_read(b)) is True
    # Araya farklı bir okuma girerse sayaç sıfırlanır.
    d = FEN["endgame"]
    assert worker._confirm(_fake_read(c)) is False
    assert worker._confirm(_fake_read(d)) is False
    assert worker._confirm(_fake_read(c)) is False
    assert worker._confirm(_fake_read(c)) is True


def test_miss_and_lost_notifications(library):
    worker, col = _make_worker(library)
    worker._had_board = True
    worker._handle_miss("yok")
    assert col.lost == []
    worker._handle_miss("yok")
    assert ("Tahta aranıyor…", "warn") in col.statuses
    assert col.lost == []
    worker._handle_miss("Tahta bulunamadı (test)")
    assert col.lost == ["Tahta bulunamadı (test)"]
    # Kayıp bir kez bildirilir; sonraki kaçırmalar tekrar bildirmez.
    worker._handle_miss("yok")
    assert len(col.lost) == 1

    worker2, col2 = _make_worker(library)
    worker2._had_board = True
    for _ in range(3):
        worker2._handle_invalid_read()
    assert len(col2.lost) == 1 and "okunamadı" in col2.lost[0]
    assert ("Tahta okunamadı — tahta yönünü deneyin", "warn") in col2.statuses


def test_stop_is_idempotent_and_disabled_worker_idles(library, monkeypatch):
    holder = {"n": 0}
    win = WindowInfo(id="{test-win}", title="T", class_name="firefox", x=0.0, y=0.0, width=1400.0, height=980.0)
    _install_window_mocks(monkeypatch, {"page": _page(FEN["italian"], library=library)}, win)
    cfg = Config(capture_mode="window", scan_interval_ms=150, enabled=False)
    col = Collector()
    worker = ScanWorker(cfg, library, emit_result=col.result, emit_status=col.status, emit_board_lost=col.board_lost)
    worker.start()
    time.sleep(0.4)
    assert col.payloads == []  # duraklatılmışken tarama yapılmaz
    worker.stop()
    worker.stop()
    worker.join(2.0)
    assert not worker.is_alive() and worker.stopped


def test_bad_engine_failure_in_window_mode_reports_error(library, monkeypatch):
    # Yakalama hata verirse çalışan ölmez, durum mesajı yayınlar ve tekrar dener.
    def failing_capture(wid):
        raise scanner_mod.CaptureError("pencere yok")

    win = WindowInfo(id="{test-win}", title="T", class_name="firefox", x=0.0, y=0.0, width=1400.0, height=980.0)
    monkeypatch.setattr(scanner_mod, "capture_window", failing_capture)
    monkeypatch.setattr(scanner_mod, "capture_workspace_with_fallback", lambda: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(wininfo, "browser_windows", lambda *a, **k: [win])
    cfg = Config(capture_mode="window", scan_interval_ms=150)
    col = Collector()
    worker = ScanWorker(cfg, library, emit_result=col.result, emit_status=col.status, emit_board_lost=col.board_lost)
    worker.start()
    try:
        deadline = time.time() + 5.0
        while not col.statuses and time.time() < deadline:
            time.sleep(0.05)
    finally:
        worker.stop()
        worker.join(3.0)
    assert col.statuses and col.statuses[0] == ("Tahta aranıyor…", "warn")
    assert not worker.is_alive()

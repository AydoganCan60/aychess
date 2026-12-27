"""Stockfish analizi: arka plan çalışanı, ilerleme ve iptal yönetimi.

EngineService bir arka plan iş parçacığında python-chess ``SimpleEngine``
kullanır. Yeni bir pozisyon geldiğinde süren analiz durdurulur (engine'e
``stop`` gönderilir), eski isteğin geç gelen sonuçları sıra numarasıyla
yok sayılır. Arayüz tarafı callback'leri Qt sinyali üzerinden ana iş
parçacığına aktarmalıdır; bu modül Qt'den bağımsızdır.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Callable

import chess
import chess.engine

# Motor alt süreci beklenmedik şekilde sonlandığında (örn. OOM, çökme) atılan
# istisnalar. Bu durumda analiz sessizce taze bir motorla yeniden denenir.
_ENGINE_DEAD_ERRORS = (chess.engine.EngineTerminatedError, BrokenPipeError, ConnectionResetError)


@dataclass(frozen=True)
class Line:
    """Tek bir motor varyasyonu (MultiPV satırı). Tüm puanlar BEYAZ bakış açısıyladır."""

    rank: int  # 1 = en iyi hamle
    score_cp: int | None  # santipiyon (beyaz lehine pozitif)
    mate: int | None  # beyaz lehine mat hamle sayısı (negatif: siyah mat eder)
    depth: int
    uci_pv: tuple[str, ...]
    san_pv: tuple[str, ...]

    @property
    def first_uci(self) -> str:
        return self.uci_pv[0] if self.uci_pv else ""

    @property
    def first_san(self) -> str:
        return self.san_pv[0] if self.san_pv else ""

    @property
    def score_text(self) -> str:
        if self.mate is not None:
            return f"#{self.mate}" if self.mate > 0 else f"#-{abs(self.mate)}"
        if self.score_cp is None:
            return "0.00"
        pawns = self.score_cp / 100.0
        if abs(self.score_cp) < 1:
            return "+0.00" if self.score_cp >= 0 else "-0.00"
        return f"{pawns:+.2f}"

    @property
    def pv_text(self) -> str:
        return " ".join(self.san_pv)


@dataclass(frozen=True)
class Analysis:
    """Bir pozisyon için motor güncellemesi (ara ya da nihai)."""

    fen: str
    seq: int
    lines: tuple[Line, ...] = ()
    depth: int = 0
    final: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def best(self) -> Line | None:
        return self.lines[0] if self.lines else None


@dataclass
class _Request:
    seq: int
    fen: str
    depth: int
    movetime_ms: int
    multipv: int
    callback: Callable[[Analysis], None]
    started_at: float = 0.0
    retries: int = 0  # motor beklenmedik şekilde öldüğünde kaç kez yeniden denendi


def _parse_info(board: chess.Board, info: dict, started_at: float) -> Line | None:
    """python-chess info sözlüğünü Line'a çevirir; eksik/yarım bilgide None."""
    score = info.get("score")
    pv = info.get("pv")
    if score is None or not pv:
        return None
    try:
        white = score.pov(chess.WHITE)
        mate = white.mate() if white.is_mate() else None
        cp = None if mate is not None else white.score()
    except Exception:
        return None
    san: list[str] = []
    temp = board.copy(stack=False)
    for move in pv[:14]:
        try:
            san.append(temp.san(move))
            temp.push(move)
        except Exception:
            break
    uci = tuple(move.uci() for move in pv)
    rank = int(info.get("multipv", 1) or 1)
    return Line(
        rank=rank,
        score_cp=cp,
        mate=mate,
        depth=int(info.get("depth", 0) or 0),
        uci_pv=uci,
        san_pv=tuple(san),
    )


class EngineService:
    """Stockfish'i ayrı bir iş parçacığında yönetir; istekler kuyruğun son halini alır."""

    def __init__(self, engine_path: str, threads: int = 0, hash_mb: int = 128):
        self.engine_path = engine_path
        self.threads = threads
        self.hash_mb = hash_mb
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: _Request | None = None
        self._current: _Request | None = None
        self._handle: chess.engine.SimpleAnalysisResult | None = None
        self._seq = 0
        self._closing = False
        self._thread: threading.Thread | None = None
        self._engine: chess.engine.SimpleEngine | None = None

    # ---- Genel API -------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._cond:
            self._closing = False
            self._thread = threading.Thread(target=self._run, name="aychess-engine", daemon=True)
            self._thread.start()

    def submit(self, fen: str, depth: int, movetime_ms: int, multipv: int, callback: Callable[[Analysis], None]) -> int:
        """Yeni analiz isteği koyar; süren analiz varsa durdurur. İstek sırası döner."""
        with self._cond:
            self._seq += 1
            request = _Request(
                seq=self._seq,
                fen=fen,
                depth=max(0, int(depth)),
                movetime_ms=max(0, int(movetime_ms)),
                multipv=max(1, int(multipv)),
                callback=callback,
            )
            self._pending = request
            handle = self._handle
            self._cond.notify_all()
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass
        return request.seq

    def cancel(self) -> None:
        """Bekleyen isteği iptal eder ve süren analizi durdurur (sonuç yok sayılır)."""
        with self._cond:
            self._pending = None
            handle = self._handle
            self._cond.notify_all()
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._closing = True
            self._pending = None
            handle = self._handle
            self._cond.notify_all()
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._thread = None

    # ---- İş parçacığı -----------------------------------------------------

    def _new_engine(self) -> chess.engine.SimpleEngine:
        engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
        options: dict = {"Hash": int(self.hash_mb)}
        threads = self.threads
        if threads <= 0:
            cpu = os.cpu_count() or 2
            threads = max(1, min(4, cpu // 2 or 1))
        if "Threads" in engine.options:
            options["Threads"] = int(threads)
        if "Hash" not in engine.options:
            options.pop("Hash", None)
        if options:
            try:
                engine.configure(options)
            except Exception:
                pass
        return engine

    def _drop_engine(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass

    def _requeue_after_death(self, request: _Request) -> bool:
        """Motor beklenmedik şekilde öldüyse isteği taze motorla bir kez yeniden dener.

        Daha yeni bir istek bekliyorsa (bu istek geçersiz kılınmışsa) ya da
        istek zaten yeniden denendiyse ``False`` döner; çağıran taraf hatayı
        bildirir.
        """
        if request.retries >= 1 or self._closing:
            return False
        with self._cond:
            if self._pending is not None:
                return False  # daha yeni bir istek var; bunu tekrar denemeye değmez
            request.retries += 1
            self._pending = request
            self._cond.notify_all()
        return True

    def _emit(self, request: _Request, analysis: Analysis) -> None:
        try:
            request.callback(analysis)
        except Exception:
            # Arayüz callback'i hata verse bile motor çalışmaya devam etmeli.
            pass

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._closing:
                    self._cond.wait(0.5)
                if self._closing:
                    break
                request = self._pending
                self._pending = None
                self._current = request
                request.started_at = time.perf_counter()
            self._analyze(request)
            with self._cond:
                if self._current is request:
                    self._current = None
                    self._handle = None
                closing = self._closing
            if closing:
                break
        self._drop_engine()

    def _analyze(self, request: _Request) -> None:
        try:
            board = chess.Board(request.fen)
        except ValueError as exc:
            self._emit(request, Analysis(fen=request.fen, seq=request.seq, final=True, error=f"geçersiz FEN: {exc}"))
            return
        if board.is_game_over():
            self._emit(request, Analysis(fen=request.fen, seq=request.seq, lines=(), depth=0, final=True))
            return

        if self._engine is None:
            try:
                self._engine = self._new_engine()
            except Exception as exc:
                self._emit(
                    request,
                    Analysis(fen=request.fen, seq=request.seq, final=True, error=f"Stockfish başlatılamadı: {exc}"),
                )
                return

        depth = request.depth if request.depth > 0 else None
        time_limit = request.movetime_ms / 1000.0 if request.movetime_ms > 0 else None
        limit = chess.engine.Limit(depth=depth, time=time_limit)
        lines: dict[int, Line] = {}
        try:
            handle = self._engine.analysis(board, limit, multipv=request.multipv)
        except Exception as exc:
            self._drop_engine()
            if isinstance(exc, _ENGINE_DEAD_ERRORS) and self._requeue_after_death(request):
                return
            self._emit(request, Analysis(fen=request.fen, seq=request.seq, final=True, error=f"analiz başlatılamadı: {exc}"))
            return

        with self._cond:
            self._handle = handle
            superseded = self._pending is not None or self._current is not request
        if superseded:
            try:
                handle.stop()
            except Exception:
                pass

        last_emit = 0.0
        error: str | None = None
        try:
            with handle:
                for info in handle:
                    line = _parse_info(board, info, request.started_at)
                    if line is not None:
                        lines[line.rank] = line
                    now = time.perf_counter()
                    with self._cond:
                        still_current = self._current is request and not self._closing
                        pending = self._pending is not None
                    if not still_current:
                        break
                    # Her bilgi satırında değil, ~80 ms'de bir arayüzü güncelle.
                    if line is not None and (now - last_emit >= 0.08):
                        last_emit = now
                        ordered = tuple(lines[k] for k in sorted(lines))
                        self._emit(
                            request,
                            Analysis(
                                fen=request.fen,
                                seq=request.seq,
                                lines=ordered,
                                depth=max((ln.depth for ln in ordered), default=0),
                                final=False,
                                elapsed_ms=(now - request.started_at) * 1000.0,
                            ),
                        )
                    if pending:
                        try:
                            handle.stop()
                        except Exception:
                            pass
        except Exception as exc:
            self._drop_engine()
            if isinstance(exc, _ENGINE_DEAD_ERRORS) and self._requeue_after_death(request):
                return
            error = f"motor hatası: {exc}"

        with self._cond:
            still_current = self._current is request and not self._closing and self._pending is None
            self._handle = None

        if still_current:
            ordered = tuple(lines[k] for k in sorted(lines))
            elapsed = (time.perf_counter() - request.started_at) * 1000.0
            self._emit(
                request,
                Analysis(
                    fen=request.fen,
                    seq=request.seq,
                    lines=ordered,
                    depth=max((ln.depth for ln in ordered), default=0),
                    final=True,
                    error=error,
                    elapsed_ms=elapsed,
                ),
            )


def analyze_sync(
    engine_path: str,
    fen: str,
    depth: int = 12,
    movetime_ms: int = 1500,
    multipv: int = 1,
    timeout: float = 20.0,
) -> Analysis:
    """Test ve komut satırı için eşzamanlı analiz yardımcısı."""
    done = threading.Event()
    result: list[Analysis] = []

    def callback(update: Analysis) -> None:
        if update.final or update.error:
            result.append(update)
            done.set()

    service = EngineService(engine_path)
    service.start()
    try:
        service.submit(fen, depth, movetime_ms, multipv, callback)
        if not done.wait(timeout):
            raise TimeoutError("motor zamanında yanıt vermedi")
        if not result:
            raise RuntimeError("motor sonucu boş")
        return result[-1]
    finally:
        service.close()

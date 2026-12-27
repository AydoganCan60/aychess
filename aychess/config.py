"""Uygulama ayarları: yükleme, doğrulama ve JSON olarak kaydetme."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

CAPTURE_MODES = ("auto", "window", "workspace")
ORIENTATIONS = ("white", "black")
AUTO_PLAY_INPUTS = ("drag", "click")  # drag: sürükle-bırak, click: iki kez tıkla


def config_path() -> Path:
    override = os.environ.get("AYCHESS_CONFIG")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "aychess" / "config.json"


@dataclass
class Config:
    """Kullanıcı ayarları. Tüm alanlar JSON'a doğrudan yazılabilir."""

    engine_path: str = "/usr/bin/stockfish"
    depth: int = 16  # 0 = yalnızca süre sınırı
    movetime_ms: int = 1000  # 0 = yalnızca derinlik sınırı
    multipv: int = 2  # 1..5 (kaç varyasyon analiz edilip ok olarak çizileceği)
    scan_interval_ms: int = 450  # iki ekran taraması arası süre
    capture_mode: str = "auto"  # auto | window | workspace
    orientation: str = "white"  # white: beyaz altta, black: siyah altta
    overlay_enabled: bool = True
    always_on_top: bool = False  # panel/overlay pencerelerini diğer uygulamaların üzerinde tut
    show_opponent_move: bool = True  # rakip sırasındayken motor oklarını çiz (kapalıysa gizle)
    auto_play: bool = False  # sıra gelince motorun en iyi hamlesini otomatik oyna
    auto_play_input: str = "drag"  # drag: sürükle-bırak, click: iki kez tıkla
    auto_play_delay_ms: int = 400  # hamleyi oynamadan önce beklenecek süre (0 = anında)
    book: str = "Basic"  # açılış kitabı adı ("" = yok); Books/<ad>.book
    show_turn: bool = True
    show_eval: bool = True
    enabled: bool = True  # tarama açık mı
    engine_threads: int = 0  # 0 = otomatik
    hash_mb: int = 128

    def normalized(self) -> "Config":
        """Değerleri güvenli aralıklara çeker; geçersizleri varsayılana döndürür."""
        defaults = Config()
        out = Config()

        def as_int(value, fallback: int) -> int:
            try:
                if isinstance(value, bool):
                    raise TypeError
                return int(value)
            except (TypeError, ValueError):
                return fallback

        def as_bool(value, fallback: bool) -> bool:
            if isinstance(value, bool):
                return value
            return fallback

        out.engine_path = str(self.engine_path).strip() if isinstance(self.engine_path, str) and self.engine_path.strip() else defaults.engine_path
        out.depth = max(0, min(40, as_int(self.depth, defaults.depth)))
        out.movetime_ms = max(0, min(60000, as_int(self.movetime_ms, defaults.movetime_ms)))
        if out.depth == 0 and out.movetime_ms == 0:
            out.movetime_ms = defaults.movetime_ms
        out.multipv = max(1, min(5, as_int(self.multipv, defaults.multipv)))
        out.scan_interval_ms = max(150, min(5000, as_int(self.scan_interval_ms, defaults.scan_interval_ms)))
        out.capture_mode = self.capture_mode if self.capture_mode in CAPTURE_MODES else defaults.capture_mode
        out.orientation = self.orientation if self.orientation in ORIENTATIONS else defaults.orientation
        out.overlay_enabled = as_bool(self.overlay_enabled, defaults.overlay_enabled)
        out.always_on_top = as_bool(self.always_on_top, defaults.always_on_top)
        out.show_opponent_move = as_bool(self.show_opponent_move, defaults.show_opponent_move)
        out.auto_play = as_bool(self.auto_play, defaults.auto_play)
        out.auto_play_input = self.auto_play_input if self.auto_play_input in AUTO_PLAY_INPUTS else defaults.auto_play_input
        out.auto_play_delay_ms = max(0, min(5000, as_int(self.auto_play_delay_ms, defaults.auto_play_delay_ms)))
        out.book = self.book.strip() if isinstance(self.book, str) else defaults.book
        out.show_turn = as_bool(self.show_turn, defaults.show_turn)
        out.show_eval = as_bool(self.show_eval, defaults.show_eval)
        out.enabled = as_bool(self.enabled, defaults.enabled)
        out.engine_threads = max(0, min(64, as_int(self.engine_threads, defaults.engine_threads)))
        out.hash_mb = max(16, min(4096, as_int(self.hash_mb, defaults.hash_mb)))
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        if not isinstance(data, dict):
            return cls()
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        return cfg.normalized()

    def copy(self) -> "Config":
        return Config(**self.to_dict())


def load_config(path: Path | None = None) -> Config:
    """Ayarları okur; dosya yoksa ya da bozuksa varsayılanları döndürür."""
    target = Path(path) if path is not None else config_path()
    try:
        text = target.read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, ValueError):
        return Config()
    return Config.from_dict(data)


def save_config(cfg: Config, path: Path | None = None) -> Path:
    """Ayarları atomik biçimde yazar (geçici dosya + rename)."""
    target = Path(path) if path is not None else config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg.normalized().to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target

from __future__ import annotations

import json

from aychess.config import Config, config_path, load_config, save_config


def test_defaults_are_sane():
    cfg = Config()
    assert cfg.engine_path == "/usr/bin/stockfish"
    assert cfg.depth > 0 and cfg.movetime_ms > 0
    assert 1 <= cfg.multipv <= 5
    assert cfg.capture_mode in ("auto", "window", "workspace")
    assert cfg.orientation in ("white", "black")
    assert cfg.overlay_enabled and cfg.enabled
    assert cfg.always_on_top is False
    assert cfg.show_opponent_move is True
    assert cfg.auto_play is False
    assert cfg.auto_play_input in ("drag", "click")
    assert cfg.auto_play_delay_ms == 400
    assert cfg.book == "Basic"
    assert cfg == cfg.normalized()


def test_normalized_clamps_and_repairs():
    cfg = Config(
        engine_path="   ",
        depth=999,
        movetime_ms=-5,
        multipv=0,
        scan_interval_ms=1,
        capture_mode="bogus",
        orientation="sideways",
        engine_threads=1000,
        hash_mb=1,
        auto_play_input="sideways",
        auto_play_delay_ms=99999,
        book=123,
    ).normalized()
    assert cfg.engine_path == Config().engine_path
    assert cfg.depth == 40
    assert cfg.movetime_ms == 0
    assert cfg.multipv == 1
    assert cfg.scan_interval_ms == 150
    assert cfg.capture_mode == "auto"
    assert cfg.orientation == "white"
    assert cfg.engine_threads == 64
    assert cfg.hash_mb == 16
    assert cfg.auto_play_input == "drag"
    assert cfg.auto_play_delay_ms == 5000
    assert cfg.book == Config().book


def test_normalized_rejects_both_limits_zero():
    cfg = Config(depth=0, movetime_ms=0).normalized()
    # İkisi birden sınırsız olamaz; süre varsayılana döner.
    assert cfg.depth == 0
    assert cfg.movetime_ms == Config().movetime_ms


def test_normalized_handles_wrong_types():
    cfg = Config.from_dict(
        {
            "depth": "abc",
            "movetime_ms": None,
            "multipv": True,  # bool sayı olarak kabul edilmemeli
            "scan_interval_ms": 12.9,
            "overlay_enabled": "evet",  # bool değil → varsayılan
            "always_on_top": "evet",  # bool değil → varsayılan
            "show_opponent_move": "hayir",  # bool değil → varsayılan
            "auto_play": "evet",  # bool değil → varsayılan
            "auto_play_input": "bogus",  # geçersiz → varsayılan
            "auto_play_delay_ms": "abc",  # sayı değil → varsayılan
            "book": 123,  # str değil → varsayılan
            "enabled": False,
            "show_turn": False,
            "hash_mb": "256",
            "unknown_field": 123,
        }
    )
    assert cfg.depth == Config().depth
    assert cfg.movetime_ms == Config().movetime_ms
    assert cfg.multipv == Config().multipv
    assert cfg.scan_interval_ms == 150  # 12.9 -> 12 -> alt sınır
    assert cfg.overlay_enabled is True
    assert cfg.always_on_top is False
    assert cfg.show_opponent_move is True
    assert cfg.auto_play is False
    assert cfg.auto_play_input == "drag"
    assert cfg.auto_play_delay_ms == 400
    assert cfg.book == Config().book
    assert cfg.enabled is False and cfg.show_turn is False
    assert cfg.hash_mb == 256


def test_from_dict_non_dict_returns_defaults():
    assert Config.from_dict([]) == Config()  # type: ignore[arg-type]
    assert Config.from_dict(None) == Config()  # type: ignore[arg-type]


def test_copy_is_independent():
    cfg = Config(depth=12)
    other = cfg.copy()
    other.depth = 20
    assert cfg.depth == 12 and other.depth == 20


def test_save_and_load_roundtrip(tmp_path):
    target = tmp_path / "sub" / "config.json"
    cfg = Config(engine_path="/opt/sf", depth=22, movetime_ms=2500, multipv=4, orientation="black", scan_interval_ms=700)
    written = save_config(cfg, target)
    assert written == target
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["depth"] == 22 and data["orientation"] == "black"
    assert not (tmp_path / "sub" / "config.json.tmp").exists()
    assert load_config(target) == cfg


def test_load_missing_or_corrupt_returns_defaults(tmp_path):
    assert load_config(tmp_path / "nope.json") == Config()
    bad = tmp_path / "bad.json"
    bad.write_text("{ bu json değil", encoding="utf-8")
    assert load_config(bad) == Config()
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"depth": 8}), encoding="utf-8")
    loaded = load_config(partial)
    assert loaded.depth == 8 and loaded.multipv == Config().multipv


def test_config_path_env_override(monkeypatch, tmp_path):
    custom = tmp_path / "custom.json"
    monkeypatch.setenv("AYCHESS_CONFIG", str(custom))
    assert config_path() == custom

    monkeypatch.delenv("AYCHESS_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config_path() == tmp_path / "xdg" / "aychess" / "config.json"

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert config_path() == tmp_path / "home" / ".config" / "aychess" / "config.json"

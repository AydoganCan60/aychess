from __future__ import annotations

import os

import pytest

from aychess import wininfo
from aychess.wininfo import WindowCache, WindowInfo


class FakeKdotool:
    """kdotool çağrılarını taklit eden küçük tablo."""

    def __init__(self, geometry=None, class_names=None, titles=None, searches=None, active="{act}"):
        self.geometry = geometry or {}
        self.class_names = class_names or {}
        self.titles = titles or {}
        self.searches = searches or {}
        self.active = active
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str, timeout: float = 2.0):
        self.calls.append(tuple(args))
        cmd = args[0] if args else ""
        if cmd == "getwindowgeometry":
            return self.geometry.get(args[1])
        if cmd == "getwindowclassname":
            return self.class_names.get(args[1])
        if cmd == "getwindowname":
            return self.titles.get(args[1])
        if cmd == "search":
            pattern = args[-1]
            return self.searches.get(pattern, "")
        if cmd == "getactivewindow":
            return (self.active + "\n") if self.active else ""
        if cmd in ("windowactivate", "windowmove", "windowstate"):
            return ""
        return None


def _geo(x: float, y: float, w: float, h: float) -> str:
    return f"Window {{id}}\n  Position: {x},{y}\n  Geometry: {w}x{h}\n"


def test_window_info_parses_decimal_geometry(monkeypatch):
    fake = FakeKdotool(
        geometry={"{a}": _geo(1265.729883900807, 117.61613572631701, 404.5, 652.25)},
        class_names={"{a}": "firefox\n"},
        titles={"{a}": "chess.com — Mozilla Firefox\n"},
    )
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    info = wininfo.window_info("{a}")
    assert info is not None
    assert info.id == "{a}" and info.class_name == "firefox" and info.title == "chess.com — Mozilla Firefox"
    assert info.x == pytest.approx(1265.729883900807)
    assert info.y == pytest.approx(117.61613572631701)
    assert info.width == pytest.approx(404.5) and info.height == pytest.approx(652.25)
    assert info.area == pytest.approx(404.5 * 652.25)
    assert info.center == pytest.approx((1265.729883900807 + 404.5 / 2, 117.61613572631701 + 652.25 / 2))


def test_window_info_missing_or_unparsable(monkeypatch):
    fake = FakeKdotool(geometry={"{bad}": "hiçbir şey yok"})
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    assert wininfo.window_info("{yok}") is None
    assert wininfo.window_info("{bad}") is None


def test_window_info_can_skip_title_and_class(monkeypatch):
    fake = FakeKdotool(geometry={"{a}": _geo(1, 2, 3, 4)})
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    info = wininfo.window_info("{a}", title=False, class_name=False)
    assert info is not None and info.title == "" and info.class_name == ""
    assert all(call[0] == "getwindowgeometry" for call in fake.calls)


def test_active_window_and_activation(monkeypatch):
    fake = FakeKdotool(active="{act-1}")
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    assert wininfo.active_window() == "{act-1}"
    assert wininfo.activate_window("{act-1}") is True
    assert wininfo.window_move("{act-1}", 10.7, 20.2) is True
    assert ("windowmove", "{act-1}", "10", "20") in fake.calls

    fake.active = "gecersiz"
    assert wininfo.active_window() is None
    # Geçersiz kimliklerle kdotool hiç çağrılmaz.
    before = len(fake.calls)
    assert wininfo.activate_window("abc") is False
    assert wininfo.window_move("", 1, 2) is False
    assert len(fake.calls) == before


def test_set_always_on_top(monkeypatch):
    fake = FakeKdotool()
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    assert wininfo.set_always_on_top("{w}", True) is True
    assert ("windowstate", "--add", "above", "{w}") in fake.calls
    assert wininfo.set_always_on_top("{w}", False) is True
    assert ("windowstate", "--remove", "above", "{w}") in fake.calls
    # Geçersiz kimliklerle kdotool hiç çağrılmaz.
    before = len(fake.calls)
    assert wininfo.set_always_on_top("abc", True) is False
    assert wininfo.set_always_on_top("", True) is False
    assert len(fake.calls) == before


def test_search_windows_parses_only_ids(monkeypatch):
    fake = FakeKdotool(searches={"firefox|chromium": "{1}\n{2}\n  \nbozuk\n"})
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    assert wininfo.search_windows("firefox|chromium") == ["{1}", "{2}"]
    assert fake.calls[-1] == ("search", "--class", "firefox|chromium")
    assert wininfo.search_windows("^aychess", by_class=False, by_name=True) == []
    assert fake.calls[-1] == ("search", "--name", "^aychess")


def test_panel_window_id(monkeypatch):
    import re

    pattern = "^" + re.escape("aychess Paneli")
    fake = FakeKdotool(searches={pattern: "{p}\n"})
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    assert wininfo.panel_window_id("aychess Paneli") == "{p}"
    assert ("search", "--name", pattern) in fake.calls


def test_browser_windows_filters_and_sorts(monkeypatch):
    wins = {
        "{big}": (0.0, 0.0, 1920.0, 1080.0),
        "{small}": (10.0, 10.0, 300.0, 200.0),  # çok küçük (yardımcı pencere)
        "{offscreen}": (-5000.0, 100.0, 800.0, 600.0),  # tamamen ekran dışı
        "{second}": (1920.0, 0.0, 1440.0, 900.0),
        "{helper}": (-790.0, 10.0, 800.0, 600.0),  # sol kenarı aşırı negatif
    }
    fake = FakeKdotool(
        geometry={wid: _geo(*rect) for wid, rect in wins.items()},
        class_names={wid: "Firefox" for wid in wins},
        titles={wid: "Pencere " + wid for wid in wins},
        searches={wininfo.BROWSER_CLASS_PATTERN: "\n".join(wins) + "\n"},
    )
    monkeypatch.setattr(wininfo, "_kdotool", fake)
    found = wininfo.browser_windows()
    assert [w.id for w in found] == ["{big}", "{second}"]
    # Aynı pencere iki kez listelense bile tekrar eklenmez.
    fake.searches[wininfo.BROWSER_CLASS_PATTERN] = "{big}\n{big}\n"
    assert [w.id for w in wininfo.browser_windows()] == ["{big}"]


def test_window_cache_ttl_and_invalidate(monkeypatch):
    calls = {"n": 0}

    def fake_browsers(min_width=480.0, min_height=360.0):
        calls["n"] += 1
        return [WindowInfo(id=f"{{w{calls['n']}}}", title="", class_name="", x=0, y=0, width=1000, height=800)]

    monkeypatch.setattr(wininfo, "browser_windows", fake_browsers)
    cache = WindowCache(ttl_s=60.0)
    first = cache.browsers()
    second = cache.browsers()
    assert calls["n"] == 1
    assert first == second and first[0].id == "{w1}"
    cache.invalidate()
    third = cache.browsers()
    assert calls["n"] == 2 and third[0].id == "{w2}"
    # force=True önbelleği atlar.
    cache.browsers(force=True)
    assert calls["n"] == 3
    # Dönen liste kopyadır.
    third.append("x")  # type: ignore[arg-type]
    assert len(cache.browsers()) == 1


def test_kdotool_available(monkeypatch):
    monkeypatch.setattr(wininfo.shutil, "which", lambda name: "/usr/bin/kdotool" if name == "kdotool" else None)
    assert wininfo.kdotool_available() is True
    monkeypatch.setattr(wininfo.shutil, "which", lambda name: None)
    assert wininfo.kdotool_available() is False
    assert wininfo._kdotool("getactivewindow") is None


@pytest.mark.skipif(os.environ.get("AYCHESS_LIVE_TESTS") != "1", reason="AYCHESS_LIVE_TESTS=1 ile canlı test")
def test_live_kdotool():
    if not wininfo.kdotool_available():
        pytest.skip("kdotool yok")
    active = wininfo.active_window()
    assert active is not None and active.startswith("{")
    info = wininfo.window_info(active)
    assert info is not None and info.width > 0 and info.height > 0

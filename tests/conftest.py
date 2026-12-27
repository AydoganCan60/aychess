"""pytest ortak ayarları: Qt'yi ekransız (offscreen) çalıştır, yardımcı fixture'lar."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Qt testleri gerçek masaüstüne dokunmasın.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolate_books(tmp_path_factory):
    """Testler gerçek Books/ klasörünü yükleyip önbellek yazmasın."""
    os.environ.setdefault("AYCHESS_BOOKS", str(tmp_path_factory.mktemp("books")))
    yield


@pytest.fixture(scope="session")
def qapp():
    """Tüm Qt testleri için tek QApplication."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="session")
def library():
    from aychess.pieces import PieceLibrary

    return PieceLibrary()


@pytest.fixture(scope="session")
def stockfish_path() -> str | None:
    import shutil

    for candidate in ("/usr/bin/stockfish", shutil.which("stockfish")):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None

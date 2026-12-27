#!/usr/bin/env python3
"""Taş görsellerini indirir (lichess + chess.com) -> assets/pieces/<site>-<set>/.

Kullanım:
    python scripts/fetch_pieces.py            # eksik olanları indir
    python scripts/fetch_pieces.py --force    # hepsini yeniden indir
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "pieces"

# lichess: dosyalar SVG, adlandırma wK.svg / bQ.svg ...
LICHESS_SETS = [
    "cburnett", "staunty", "merida", "alpha", "california", "chessnut",
    "maestro", "cardinal", "chess7", "dubrovny", "fantasy", "icpieces",
    "leipzig", "tatiana", "companion", "horsey", "letter", "pixel",
]
LICHESS_BASE = "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece/{set}/{piece}.svg"
LICHESS_PIECES = [f"{c}{p}" for c in "wb" for p in "KQRBNP"]

# chess.com: dosyalar 150x150 PNG, adlandırma wk.png / bq.png ...
CHESSCOM_SETS = [
    "neo", "classic", "wood", "glass", "newspaper", "icy_sea", "sky", "dark",
    "neon", "3d_wood", "3d_staunton", "game_room", "marble", "vintage",
]
CHESSCOM_BASE = "https://images.chesscomfiles.com/chess-themes/pieces/{set}/150/{piece}.png"
CHESSCOM_PIECES = [f"{c}{p}" for c in "wb" for p in "kqrbnp"]

# chess.com CDN'i tarayıcı dışı istekleri engelliyor; normal tarayıcı başlıkları gerekli.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:146.0) Gecko/20100101 Firefox/146.0",
    "Referer": "https://www.chess.com/",
    "Accept": "image/avif,image/webp,image/png,*/*;q=0.8",
}


def fetch(url: str, dest: Path, timeout: float = 20.0) -> None:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    if not data:
        raise ValueError("boş yanıt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="var olan dosyaları da yeniden indir")
    args = parser.parse_args()

    jobs: list[tuple[str, str, Path]] = []
    for name in LICHESS_SETS:
        for piece in LICHESS_PIECES:
            jobs.append((
                LICHESS_BASE.format(set=name, piece=piece),
                f"lichess-{name}",
                OUT / f"lichess-{name}" / f"{piece}.svg",
            ))
    for name in CHESSCOM_SETS:
        for piece in CHESSCOM_PIECES:
            jobs.append((
                CHESSCOM_BASE.format(set=name, piece=piece),
                f"chesscom-{name}",
                OUT / f"chesscom-{name}" / f"{piece}.png",
            ))

    ok = skipped = failed = 0
    for url, set_id, dest in jobs:
        if dest.exists() and not args.force:
            skipped += 1
            continue
        try:
            fetch(url, dest)
            ok += 1
        except (urllib.error.URLError, OSError, ValueError) as exc:
            failed += 1
            print(f"HATA {set_id}/{dest.name}: {exc}", file=sys.stderr)

    print(f"indirilen: {ok}, zaten var: {skipped}, hatalı: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

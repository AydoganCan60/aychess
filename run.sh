#!/usr/bin/env bash
# aychess — satranç tahtası algılama ve Stockfish analiz overlay'ini başlatır.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_PY="$ROOT_DIR/.venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "Hata: .venv bulunamadı. Önce sanal ortamı oluşturun:" >&2
    echo "  python3 -m venv --system-site-packages .venv" >&2
    echo "  .venv/bin/python -m pip install -r requirements.txt" >&2
    exit 1
fi

# İsteğe bağlı: ayar dosyasını burada geçersiz kılabilirsiniz.
# export AYCHESS_CONFIG="$HOME/.config/aychess/config.json"

exec "$VENV_PY" -m aychess "$@"

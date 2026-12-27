# ♞ aychess

[![Python](https://img.shields.io/badge/Python-3.14-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Qt](https://img.shields.io/badge/Qt-PySide6-41cd52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython/)
[![Platform](https://img.shields.io/badge/Platform-KDE%20Plasma%20Wayland-1d99f3?logo=kde&logoColor=white)](https://kde.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Tarayıcıdaki (chess.com / lichess) satranç tahtasını ekran görüntüsünden otomatik algılayan, canlı bir panelde gösteren, **Stockfish** ile analiz eden ve tahtanın üzerine **şeffaf, tıklama-geçirgen (click-through) overlay** ile en iyi hamle oklarını, sıra ve değerlendirmeyi çizen minimal bir **KDE Plasma (Wayland)** masaüstü uygulaması.

![aychess demo](docs/tr/demo.gif)

▶️ [Tam video](docs/tr/demo.mp4) · 🎬 [Özellik demosu](docs/tr/features.gif) · 🖼️ [Ekran görüntüsü](docs/tr/screenshot.png)

> Demo kodla üretilir — `scripts/make_demo.py` sentetik bir tahta çizer, gerçek Stockfish analizini çalıştırır ve `ffmpeg` ile videoya çevirir (ekran kaydı gerekmez).

## Özellikler

- **Wayland/KDE uyumlu** — yakalama KWin `spectacle`, pencere kontrolü `kdotool` ile.
- **Tahta algılama** — OpenCV ile tahta konumu, tahta yönü, taş seti tanıma (32 set), FEN çıkarımı.
- **Canlı panel** — önizleme, vurgulu son hamle, FEN, sıra, motor satırları (MultiPV), güven skoru.
- **Overlay** — şeffaf, tıklama-geçirgen, her zaman üstte; en iyi + alternatif hamleler ok olarak, sıra / değerlendirme rozetleri.
- **Her zaman üstte** — panel ve okları diğer pencerelerin (örn. Firefox) üzerinde tutar; üzerlerine tıklasanız bile alta inmezler.
- **Rakip hamlesi** — sıra rakipteyken motor oklarını istersen gizle.
- **Otomatik oyna** — hamleyi senin yerine oynar: önce açılış kitabı, sonra Stockfish. Sürükle-bırak ya da iki kez tıkla, ayarlanabilir gecikme.
- **Açılış kitabı** — `Books/*.book` (Basic, GM) okunur; pozisyon kitaptaysa motora sorulmadan oynanır.

## Hızlı başlangıç

```bash
git clone https://github.com/AydoganCan60/aychess.git && cd aychess
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
./run.sh
```

Sistem araçları: `spectacle`, `kdotool`, `stockfish` (demoları yeniden üretmek için `ffmpeg`).

## Ayarlar

Paneldeki **Ayarlar…** düğmesini açın. Değişiklikler `~/.config/aychess/config.json` dosyasına kaydedilir (`AYCHESS_CONFIG` ile değiştirilebilir).

- Stockfish yolu, derinlik, düşünme süresi (ms), MultiPV, tarama aralığı
- Yakalama modu: pencere / tüm ekran / otomatik
- Overlay aç-kapat, tahta yönü, motor thread / hash
- Otomatik oynatma girişi (sürükle / tıkla) ve gecikme (ms)
- Açılış kitabı (Yok / Basic / GM)

## Gereksinimler

- KDE Plasma + Wayland, `spectacle`, `kdotool`, Stockfish
- Otomatik oyna `/dev/uinput` gerektirir (`uinput` grubunda olun): `sudo usermod -aG uinput $USER` + yeniden oturum açma
- Python 3.14 + PySide6 ile test edildi

## Testler

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

Demoları yeniden üret: `QT_QPA_PLATFORM=offscreen .venv/bin/python scripts/make_demo.py all`

## Notlar

- Otomatik oyna gerçek fare girdisi üretir; imleç hareket eder. Sorumlu kullanın — çevrimiçi satranç sitelerinin kullanım şartlarını ihlal edebilir.

## Lisans

MIT — bkz. [LICENSE](LICENSE).

---

🇬🇧 English: **[README.en.md](README.en.md)**

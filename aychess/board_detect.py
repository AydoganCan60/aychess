"""Ekran görüntüsü içinde satranç tahtasını bulma yardımcıları.

Tahta, tarayıcıda dik açılarla çizildiği için eksen hizalı bir karedir.
Önce kenar haritasından kare adaylar çıkarılır, ardından her aday 8x8
damalı desen puanıyla doğrulanır. En iyi aday kenar çizgilerine göre
piksel altı hassasiyetle hizalanır.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Çok küçük tahtaları (8 kare < 160 px) yok say.
MIN_BOARD_PX = 160
# Damalı desen doğrulaması: (varyans oranı, açık-koyu renk uzaklığı) eşikleri.
# Gerçek tahtalarda oran onlarca, uzaklık > 100 olur; rastgele arayüz
# bölgeleri ~1 civarında kalır.
MIN_CHECKER_SCORE = 5.0
MIN_COLOR_DIST = 45.0
# Arama sırasında görüntünün küçültüleceği en büyük kenar.
_DETECT_MAX_DIM = 2400


@dataclass(frozen=True)
class BoardRect:
    """Tahtanın görüntü içindeki konumu (piksel)."""

    x: int
    y: int
    w: int
    h: int

    @property
    def square_w(self) -> float:
        return self.w / 8.0

    @property
    def square_h(self) -> float:
        return self.h / 8.0

    def square_box(self, row: int, col: int) -> tuple[int, int, int, int]:
        """(row, col) karesinin (x0, y0, x1, y1) piksel kutusu. row=0 en üst sıra."""
        x0 = int(round(self.x + col * self.square_w))
        x1 = int(round(self.x + (col + 1) * self.square_w))
        y0 = int(round(self.y + row * self.square_h))
        y1 = int(round(self.y + (row + 1) * self.square_h))
        return x0, y0, x1, y1

    def square_center(self, row: int, col: int) -> tuple[float, float]:
        return (self.x + (col + 0.5) * self.square_w, self.y + (row + 0.5) * self.square_h)

    def shifted(self, dx: int, dy: int) -> "BoardRect":
        return BoardRect(self.x + dx, self.y + dy, self.w, self.h)

    def scaled(self, factor: float) -> "BoardRect":
        return BoardRect(
            int(round(self.x * factor)),
            int(round(self.y * factor)),
            int(round(self.w * factor)),
            int(round(self.h * factor)),
        )

    def inside(self, width: int, height: int, margin: int = 0) -> bool:
        return (
            self.x >= margin
            and self.y >= margin
            and self.x + self.w <= width - margin
            and self.y + self.h <= height - margin
            and self.w > 0
            and self.h > 0
        )


def _cell_bg_colors(img: np.ndarray, rect: BoardRect) -> np.ndarray | None:
    """Her karenin köşelerinden kare arka plan rengini kestirir: (64, 3).

    Taşlar karenin ortasına çizildiği için dört köşedeki küçük yamalar
    genellikle kare zemin rengini korur. Dört yamanın medyanı, köşedeki
    koordinat yazısı gibi küçük bozulmaları da eler.
    """
    h_img, w_img = img.shape[:2]
    out = np.empty((64, 3), dtype=np.float32)
    i = 0
    for row in range(8):
        for col in range(8):
            x0, y0, x1, y1 = rect.square_box(row, col)
            pw = max(1, int(round((x1 - x0) * 0.10)))
            ph = max(1, int(round((y1 - y0) * 0.10)))
            patches = (
                img[y0:y0 + ph, x0:x0 + pw],
                img[y0:y0 + ph, max(x0, x1 - pw):x1],
                img[max(y0, y1 - ph):y1, x0:x0 + pw],
                img[max(y0, y1 - ph):y1, max(x0, x1 - pw):x1],
            )
            means = []
            for patch in patches:
                if patch.size and patch.shape[0] > 0 and patch.shape[1] > 0:
                    means.append(patch.reshape(-1, 3).mean(axis=0))
            if len(means) < 2:
                return None
            out[i] = np.median(np.asarray(means, dtype=np.float32), axis=0)
            i += 1
    return out


def checker_score(img: np.ndarray, rect: BoardRect) -> tuple[float, float]:
    """Aday dikdörtgenin 8x8 damalı desen olma puanı.

    Dönüş: (varyans oranı, açık-koyu renk uzaklığı). Kare zemin renkleri
    köşelerden ölçülür; iki parite grubunun medyan renkleri arasındaki fark
    "açıklanan" varyans, grup içi medyan sapma ise gürültüdür. Rastgele bir
    arayüz bölgesinde oran ~1 kalır, gerçek tahtada onlarca olur.
    """
    h_img, w_img = img.shape[:2]
    if not rect.inside(w_img, h_img) or rect.w < 32 or rect.h < 32:
        return 0.0, 0.0
    cells = _cell_bg_colors(img, rect)
    if cells is None:
        return 0.0, 0.0
    parity = np.array([(i // 8 + i % 8) % 2 for i in range(64)])
    a = cells[parity == 0]
    b = cells[parity == 1]
    med_a = np.median(a, axis=0)
    med_b = np.median(b, axis=0)
    between = float(((med_a - med_b) ** 2).sum())
    dev_a = ((a - med_a) ** 2).sum(axis=1)
    dev_b = ((b - med_b) ** 2).sum(axis=1)
    within = float(np.median(dev_a) + np.median(dev_b))
    dist = float(np.linalg.norm(med_a - med_b))
    return between / (within + 25.0), dist


def _fit_axis(profile: np.ndarray, base: int, start: float, length: float) -> tuple[float, float] | None:
    """Bir eksende 7 iç ızgara çizgisinin konumundan (başlangıç, adım) kestirir.

    profile[i]: `base + i` ile `base + i + 1` pikselleri arasındaki ortalama
    renk farkı; yani çizgi konumu (piksel sınırı) `base + i + 1`'dir.
    """
    ks: list[int] = []
    pos: list[float] = []
    n = len(profile)
    for k in range(1, 8):
        expected = start + k * length / 8.0
        i0 = int(round(expected)) - 1 - base
        lo, hi = max(1, i0 - 3), min(n - 2, i0 + 3)
        if hi < lo:
            continue
        i = lo + int(np.argmax(profile[lo:hi + 1]))
        if i <= 0 or i >= n - 1:
            continue
        g_m, g_0, g_p = float(profile[i - 1]), float(profile[i]), float(profile[i + 1])
        denom = g_m - 2.0 * g_0 + g_p
        offset = 0.5 * (g_m - g_p) / denom if abs(denom) > 1e-6 else 0.0
        offset = max(-0.5, min(0.5, offset))
        ks.append(k)
        pos.append(base + i + 1.0 + offset)
    if len(ks) < 5:
        return None
    k_arr = np.asarray(ks, dtype=np.float64)
    p_arr = np.asarray(pos, dtype=np.float64)
    for _ in range(2):
        slope, intercept = np.polyfit(k_arr, p_arr, 1)
        resid = np.abs(p_arr - (intercept + slope * k_arr))
        keep = resid <= 0.6
        if keep.all() or keep.sum() < 5:
            break
        k_arr, p_arr = k_arr[keep], p_arr[keep]
    slope, intercept = np.polyfit(k_arr, p_arr, 1)
    return float(intercept), float(slope)


def refine_rect(img: np.ndarray, rect: BoardRect) -> BoardRect:
    """Tahta dikdörtgenini iç ızgara çizgilerine en küçük karelerle oturtur.

    Aday dörtgen kenar gürültüsünden 1-3 piksel sapabilir; 7 iç çizginin
    konumunu piksel altı doğrulukla bulup doğruyu (başlangıç, adım) kestirmek
    kareleri tam sınırlarına oturtur.
    """
    pad = 6
    h_img, w_img = img.shape[:2]
    x0, y0 = max(0, rect.x - pad), max(0, rect.y - pad)
    x1, y1 = min(w_img, rect.x + rect.w + pad), min(h_img, rect.y + rect.h + pad)
    if x1 - x0 < 32 or y1 - y0 < 32 or x1 - x0 >= w_img or y1 - y0 >= h_img:
        return rect
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Dikey çizgiler: her sütun sınırında, tahta yüksekliği boyunca ortalama fark.
    # (piksel sınırı koordinatları global görüntü koordinatıdır)
    vprofile = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    fit_x = _fit_axis(vprofile, x0, float(rect.x), float(rect.w))
    # Yatay çizgiler.
    hprofile = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    fit_y = _fit_axis(hprofile, y0, float(rect.y), float(rect.h))
    if fit_x is None or fit_y is None:
        return rect

    nx0, pitch_x = fit_x
    ny0, pitch_y = fit_y
    new = BoardRect(int(round(nx0)), int(round(ny0)), int(round(8 * pitch_x)), int(round(8 * pitch_y)))
    # Sağlık kontrolü: aşırı sapma varsa veya damalı desen bozulduysa dokunma.
    if abs(new.x - rect.x) > 6 or abs(new.y - rect.y) > 6:
        return rect
    if not (0.9 <= new.w / rect.w <= 1.1 and 0.9 <= new.h / rect.h <= 1.1):
        return rect
    s0, _ = checker_score(img, rect)
    s1, _ = checker_score(img, new)
    return new if s1 >= s0 * 0.9 else rect


def _quad_candidates(work: np.ndarray, low: int, high: int) -> list[BoardRect]:
    """Canny kenarlarından kareye yakın dörtgen adayları üretir."""
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, low, high)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h_work, w_work = work.shape[:2]
    min_area = (MIN_BOARD_PX * 0.7) ** 2
    max_area = 0.93 * h_work * w_work
    out: list[BoardRect] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        for eps in (0.02, 0.035):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            x, y, w, h = cv2.boundingRect(approx)
            if w <= 0 or h <= 0:
                continue
            if not (0.90 <= w / h <= 1.10):
                continue
            out.append(BoardRect(x, y, w, h))
    return out


def detect_board(img: np.ndarray) -> BoardRect | None:
    """Görüntüdeki en olası satranç tahtasını bulur; yoksa None."""
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    h_img, w_img = img.shape[:2]
    if min(h_img, w_img) < MIN_BOARD_PX:
        return None

    # Çok geniş görüntülerde (çoklu monitör) aday aramayı küçültülmüş kopyada yap.
    factor = 1.0
    work = img
    if max(h_img, w_img) > _DETECT_MAX_DIM:
        factor = _DETECT_MAX_DIM / float(max(h_img, w_img))
        work = cv2.resize(img, (int(round(w_img * factor)), int(round(h_img * factor))), interpolation=cv2.INTER_AREA)

    candidates: list[BoardRect] = []
    for low, high in ((30, 90), (60, 160)):
        candidates.extend(_quad_candidates(work, low, high))
    if not candidates:
        return None

    best: BoardRect | None = None
    best_score = 0.0
    seen: set[tuple[int, int, int, int]] = set()
    min_side = MIN_BOARD_PX * factor
    for cand in candidates:
        if min(cand.w, cand.h) < min_side:
            continue
        full = cand.scaled(1.0 / factor) if factor != 1.0 else cand
        key = (full.x // 4, full.y // 4, full.w // 4, full.h // 4)
        if key in seen:
            continue
        seen.add(key)
        score, dist = checker_score(img, full)
        if dist < MIN_COLOR_DIST:
            continue
        if score > best_score:
            best, best_score = full, score

    if best is None or best_score < MIN_CHECKER_SCORE:
        return None
    return refine_rect(img, best)


def find_highlighted_squares(img: np.ndarray, rect: BoardRect) -> list[tuple[int, int]]:
    """Son hamle veya seçim vurgusu olabilecek en fazla 2 kareyi bulur.

    Kare zemin renkleri köşelerden ölçülür; aynı paritedeki (açık/koyu)
    karelerin medyanından belirgin sapan iki güçlü aykırı kare döndürülür.
    Dönüş: görüntü sırasına göre [(row, col), ...]. Vurgu yoksa boş liste.

    Not: Başlangıç ve hedef kare aynı renkte olabilir (piyonun çift adımı,
    fil hamlesi, çift kare giden kale/vezir); bu yüzden iki vurgu karesi
    farklı paritede olmak zorunda değildir.
    """
    colors = _cell_bg_colors(img, rect)
    if colors is None:
        return []
    result: list[tuple[float, int, int]] = []
    for parity in (0, 1):
        idx = [i for i in range(64) if (i // 8 + i % 8) % 2 == parity]
        group = colors[idx]
        med = np.median(group, axis=0)
        dists = np.linalg.norm(group - med, axis=1)
        typical = float(np.median(dists))
        # Normal karelerde renk oynaması küçüktür; vurgulu kare belirgin ayrışır.
        # 30 eşiği, köşeye taşan büyük taşların yaptığı ~16 birimlik sapmayı eler.
        for local, i in enumerate(idx):
            d = float(dists[local])
            if d > max(30.0, 5.0 * typical + 8.0):
                result.append((d, i // 8, i % 8))
    if len(result) < 2:
        return []
    result.sort(reverse=True)
    top = result[:2]
    # İki kare de güçlü aykırı olmalı; üçüncü aday varsa ondan kopuk olmalı.
    if len(result) > 2 and top[1][0] < 1.25 * result[2][0]:
        return []
    if top[1][0] < 0.45 * top[0][0]:
        return []
    return [(r, c) for _, r, c in top]

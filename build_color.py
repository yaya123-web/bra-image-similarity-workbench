# -*- coding: utf-8 -*-
"""建颜色索引：每张图算一个 HSV 联合直方图，存成 color.npy

为什么单独建
------------
运营 2026-12-07 指出「草本初色米色 vs 猫人深棕」明显不是同款却被判成相似，
拆开看那条的三路分数：
    结构 89.7% / 纹理 95.6% / 颜色 36.7%
颜色是唯一能一刀切开的证据。

但颜色不能单独当判据：#12 真同款（同款不同色）颜色也只有 35.6%。
所以用法是**条件否决**：
    结构 >= 96%  → 图基本就是同一张，颜色不重要（同款不同色）
    结构 < 96%   → 颜色必须 >= 60%，否则判不同款

在运营判过的 23 条上：准确率 82.6% / precision 85.7% / recall 85.7%
（对比 0.935 单阈值：73.9% / 100% / 57.1% —— 召回翻倍）

输出
----
    image_index/color.npy         (n, 192) float32，与 keys.json 同序
    image_index/color.meta.json
缺失的行置全零，条件否决时该条退回纯结构分。
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "image_index"

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.taobao.com/",
}

BINS = (12, 4, 4)
DIM = BINS[0] * BINS[1] * BINS[2]


def fetch(url: str, timeout: int = 20) -> bytes:
    url = quote(url.strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def strip_caption(im: Image.Image) -> Image.Image:
    """涂掉底部 22% 的营销文案条 —— 文案颜色和产品颜色无关，会污染直方图。"""
    im = im.copy()
    w, h = im.size
    st = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(st, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    g = im.convert("L")
    w, h = g.size
    px = g.load()
    left, right, top, bottom = w, 0, h, 0
    step = max(1, min(w, h) // 200)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if px[x, y] < 230:
                left, right = min(left, x), max(right, x)
                top, bottom = min(top, y), max(bottom, y)
    if right > left and bottom > top:
        mx, my = int((right - left) * 0.04), int((bottom - top) * 0.04)
        im = im.crop((max(0, left - mx), max(0, top - my),
                      min(w, right + mx), min(h, bottom + my)))
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.LANCZOS)
    return strip_caption(im)


def rgb_to_hsv_arr(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    df = mx - mn + 1e-8
    hh = np.zeros_like(mx)
    m = (mx == r)
    hh[m] = ((g - b)[m] / df[m]) % 6
    m = (mx == g) & ~(mx == r)
    hh[m] = ((b - r)[m] / df[m]) + 2
    m = (mx == b) & ~(mx == r) & ~(mx == g)
    hh[m] = ((r - g)[m] / df[m]) + 4
    hh = hh * 60.0
    s = np.where(mx > 0, df / (mx + 1e-8), 0)
    return np.stack([hh, s, mx], axis=-1)


def color_hist(im: Image.Image) -> np.ndarray:
    """HSV 联合直方图（12×4×4 = 192 桶）。

    低饱和（白/灰/黑）统一归到 H=0 —— 否则纯白产品的色相是噪声，
    会被随机分到某个桶里，导致同款的白底图和肤色图对不上。
    """
    a = np.asarray(im.resize((96, 96), Image.BILINEAR), dtype=np.uint8)
    hsv = rgb_to_hsv_arr(a)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hq = np.where(s < 0.15, 0, (h / 360.0 * BINS[0]).astype(np.int32) % BINS[0])
    sq = np.minimum((s * BINS[1]).astype(np.int32), BINS[1] - 1)
    vq = np.minimum((v * BINS[2]).astype(np.int32), BINS[2] - 1)
    idx = (hq * BINS[1] + sq) * BINS[2] + vq
    hist, _ = np.histogram(idx, bins=DIM, range=(0, DIM))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def one(item: dict):
    try:
        return color_hist(prepare(fetch(item["img_url"])))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    keys = json.loads((INDEX_DIR / "keys.json").read_text(encoding="utf-8"))
    if args.limit:
        keys = keys[: args.limit]
    print(f"要算 {len(keys)} 条的颜色")

    out = np.zeros((len(keys), DIM), dtype="float32")
    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(one, k): i for i, k in enumerate(keys)}
        for n, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            v = fut.result()
            if v is None:
                fail += 1
            else:
                out[i] = v
                ok += 1
            if n % 1000 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(keys)}  成功 {ok}  失败 {fail}  {el:.0f}s  均 {el/n:.2f}s/条")

    np.save(INDEX_DIR / "color.npy", out)
    meta = {
        "count": int(out.shape[0]), "dim": DIM, "bins": list(BINS),
        "method": "hsv-joint-hist", "region": "整图（底部文案已涂）",
        "ok": ok, "fail": fail, "zeros": int((np.abs(out).sum(axis=1) == 0).sum()),
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (INDEX_DIR / "color.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 color.npy {out.shape}  成功 {ok}  失败 {fail}  用时 {time.time()-t0:.0f}s")
    print(f"零向量 {meta['zeros']} 条")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""建纹理索引：每张图算一个 LBP 直方图，存成 texture.npy

为什么单独建
------------
运营 2026-12-07 给的清单里，「面料与纹理（蕾丝/光面/网纱/提花/莫代尔）」是款式本体特征之一，
而我现在的四区 CLIP 编码把它揉进了「罩杯区」，没有独立维度。

实测（calibration/fusion_probe.json，21 对）：
    纯结构分（线上现状）  同款 min 0.9383 / 不同款 max 0.9608  → 重叠，AUC 0.9333
    结构 0.4 : 纹理 0.6   同款 min 0.9398 / 不同款 max 0.8759  → 间隔 +0.0639，AUC 1.0000
「俞兆林 96% 但不同款」那条：结构 0.9608（误判），纹理 0.8115（一眼看穿）→ 融合 0.871。

为什么不重建 CLIP 索引
----------------------
CLIP 索引是 2048 维、重建 2.4 小时。纹理是 32 维直方图，纯 numpy 算，只受下载速度限制。
两套索引按 keys.json 的 key 对齐即可，CLIP 那边一行不用改。

为什么用罩杯区而不是整图
------------------------
整图会被背景（草地/白底/影棚布）和模特皮肤主导，背景纹理和面料纹理完全无关。
罩杯区是面料占比最高的一块。

输出
----
    image_index/texture.npy    (n, 32) float32，与 keys.json 同序
    image_index/texture.meta.json
缺失（下载失败/图太小）的行置全零，融合时该条退回纯结构分。
"""
from __future__ import annotations

import argparse
import io
import json
import os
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

# 与 build_index.PARTS 一致，只用罩杯区
CUP_BOX = (0.28, 0.76, 0.12, 0.88)
LBP_BINS = 32
CUP_SIDE = 128

_LBP_OFF = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def fetch(url: str, timeout: int = 20) -> bytes:
    url = quote(url.strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def strip_caption(im: Image.Image) -> Image.Image:
    """把底部 22% 的营销文案条涂成背景色。

    文案属于运营清单里的「促销贴片」，是干扰项，必须去掉。
    但**只涂文案不涂 logo** —— 之前实测涂掉 logo 会让判别力塌掉。
    """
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


def cup_crop(im: Image.Image) -> Image.Image:
    w, h = im.size
    y1, y2, x1, x2 = CUP_BOX
    c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
    return c.resize((CUP_SIDE, CUP_SIDE), Image.BILINEAR)


def lbp_hist(im: Image.Image, bins: int = LBP_BINS) -> np.ndarray:
    """8 邻域 LBP，按 0/1 跳变数折叠成 uniform 直方图（32 桶）。

    uniform LBP 只保留 58 种基本模式里的前 32 个高频桶 —— 对蕾丝/光面/网纱/提花差异敏感，
    对颜色和整体亮度不敏感（只比较像素相对大小），正好对应清单里「面料与纹理」这一项。
    """
    g = np.asarray(im.convert("L"), dtype=np.int16)
    h, w = g.shape
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for i, (dy, dx) in enumerate(_LBP_OFF):
        nb = g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        code |= (nb >= c).astype(np.int32) << i
    bits = ((code[:, :, None] >> np.arange(8)) & 1).astype(np.int8)
    trans = np.abs(np.diff(np.concatenate([bits, bits[:, :, :1]], axis=2), axis=2)).sum(axis=2)
    uni = np.where(trans <= 2, code, 256)
    hist, _ = np.histogram(uni, bins=bins, range=(0, 257))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def one(item: dict):
    try:
        data = fetch(item["img_url"])
        im = prepare(data)
        return lbp_hist(cup_crop(im))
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
    print(f"要对 {len(keys)} 条算纹理（与 keys.json 同序）")

    out = np.zeros((len(keys), LBP_BINS), dtype="float32")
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
            if n % 500 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(keys)}  成功 {ok}  失败 {fail}  "
                      f"{el:.0f}s  均 {el / n:.2f}s/条")

    np.save(INDEX_DIR / "texture.npy", out)
    meta = {
        "count": int(out.shape[0]), "dim": LBP_BINS,
        "region": "罩杯 (0.28-0.76, 0.12-0.88)", "side": CUP_SIDE,
        "method": "uniform-LBP-8-neighbor",
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ok": ok, "fail": fail, "zeros": int((np.abs(out).sum(axis=1) == 0).sum()),
    }
    (INDEX_DIR / "texture.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 texture.npy {out.shape}  成功 {ok}  失败 {fail}  "
          f"用时 {time.time() - t0:.0f}s")
    print(f"零向量（缺纹理）{meta['zeros']} 条，融合时这些退回纯结构分")


if __name__ == "__main__":
    main()

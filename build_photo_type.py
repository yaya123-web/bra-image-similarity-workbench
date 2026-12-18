# -*- coding: utf-8 -*-
"""识别每张主图是「平铺/白底」还是「模特上身」

为什么做这个
------------
运营清单里「拍摄角度（平铺 / 模特上身、正面 / 背面 / 侧面）」是**干扰项**：
同一个款，一个用平铺图、一个用模特图，四区裁出来的位置完全不同，分数会掉到 0.85 以下，
被判成不同款。这不是产品差异，是拍摄方式差异。

不做主体分割（没有 cv2，且平铺图和模特图的"主体"定义都不一样），
改成**识别拍摄方式并标注出来**：运营看到「左：平铺 / 右：模特上身，分数天然偏低」，
就不会把这类误判当成算法错。分数本身不动，避免引入不可解释的偏置。

判据
----
    YCbCr 肤色像素占比  —— 模特上身图有大量皮肤；平铺图几乎没有
    背景纯度           —— 平铺图多是纯白/浅灰底，颜色方差极小

    皮肤占比 >= 12% 且非纯色底  → 模特上身（1）
    否则                        → 平铺/白底（0）

输出
----
    image_index/photo_type.npy    (n,) int8，与 keys.json 同序
    image_index/photo_type.meta.json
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
from PIL import Image

BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "image_index"

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.taobao.com/",
}

SKIN_RATIO = 0.12      # 整体皮肤像素占比阈值
SKIN_TOP_RATIO = 0.06  # 上部 1/3 的皮肤占比阈值（模特图的判据）
FLAT_BG_STD = 8.0      # 背景灰度标准差低于这个视为纯色底


def fetch(url: str, timeout: int = 20) -> bytes:
    url = quote(url.strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def analyse(data: bytes) -> int:
    """返回 1=模特上身，0=平铺/白底

    v2（2026-12-07）：只按整体肤色比例判，抽验 10 张错 3 张：
      · 穿长袖校服的少女模特（肤色只占脸和手）被误判成平铺
      · 粉色产品的平铺图被当成肤色，误判成模特
    改成看**图片上部 1/3 的肤色占比** —— 模特图那里是脸/脖子/肩膀，
    平铺图那里是背景或产品本体，区分度明显更高。
    """
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if max(im.size) > 800:
        im.thumbnail((800, 800), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]

    # YCbCr 肤色判据（经典阈值，对黄种人肤色覆盖较好）
    yy = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * (r * 255) - 0.331264 * (g * 255) + 0.5 * (b * 255)
    cr = 128 + 0.5 * (r * 255) - 0.418688 * (g * 255) - 0.081312 * (b * 255)
    skin = ((cb > 77) & (cb < 127) & (cr > 133) & (cr < 173) & (yy > 0.22))

    h, w = yy.shape
    top = skin[: max(1, h // 3), :]
    skin_all = float(skin.mean())
    skin_top = float(top.mean())

    # 背景纯度：取四条边框带的灰度标准差
    band = max(2, min(h, w) // 16)
    edge = np.concatenate([
        yy[:band, :].ravel(), yy[-band:, :].ravel(),
        yy[:, :band].ravel(), yy[:, -band:].ravel()])
    bg_std = float(edge.std() * 255)

    # 模特图：上部有大片肤色（脸/颈/肩）。平铺图上部通常是背景或产品本体。
    if skin_top >= SKIN_TOP_RATIO and skin_all >= SKIN_RATIO * 0.5:
        return 1
    # 上部没肤色但整体肤色很多，且不是纯色底 → 大概率是产品局部特写带手部
    if skin_all >= SKIN_RATIO * 1.6 and bg_std >= FLAT_BG_STD * 1.5:
        return 1
    return 0


def one(item: dict):
    try:
        return analyse(fetch(item["img_url"]))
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
    print(f"要判定 {len(keys)} 条的拍摄方式")

    out = np.full((len(keys),), -1, dtype="int8")   # -1 = 未知
    ok = fail = model = 0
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
                model += v
            if n % 500 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(keys)}  成功 {ok}  失败 {fail}  "
                      f"模特图 {model}/{ok}  {el:.0f}s")

    np.save(INDEX_DIR / "photo_type.npy", out)
    meta = {
        "count": int(out.shape[0]),
        "ok": ok, "fail": fail,
        "model": int(model), "flat": int(ok - model), "unknown": int(fail),
        "skin_ratio_thr": SKIN_RATIO, "skin_top_thr": SKIN_TOP_RATIO, "bg_std_thr": FLAT_BG_STD,
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "legend": {"1": "模特上身", "0": "平铺/白底", "-1": "未知"},
    }
    (INDEX_DIR / "photo_type.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 photo_type.npy {out.shape}  成功 {ok} 失败 {fail}")
    print(f"模特上身 {model}（{model / max(1, ok) * 100:.0f}%）  平铺/白底 {ok - model}")


if __name__ == "__main__":
    main()

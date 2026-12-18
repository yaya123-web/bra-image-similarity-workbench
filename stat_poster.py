# -*- coding: utf-8 -*-
"""统计市场款主图里「营销海报」占多少

运营 2026-12-08 反馈：SecretWorld 那张赵今麦代言海报，我店和聚水潭都搜不到（最高 0.67）。
问这类图占多少、有没有别的办法。

判定思路（不需要 OCR）
----------------------
海报图和商品图的核心差别是**文字分布**：海报的文字压满四周和底部，
商品图的边缘是干净的背景。所以算「梯度幅值（边缘）」的空间分布：

    edge_out  四周 20% 边框带的平均梯度
    edge_in   中间 60% 区域的平均梯度
    ratio     edge_out / edge_in

    ratio > 1.2  → 四周比中心还"花"，典型的文字/色块压边 → 海报
    ratio < 0.8  → 中心有产品、四周干净 → 商品图

另外单独统计「底部 18% 是不是纯色条」（促销长条），这块可以直接裁掉不影响。

输出：各类占比 + 抽样清单，供人工确认阈值。
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

CACHE = Path("calibration/patch_cache")
CACHE.mkdir(parents=True, exist_ok=True)


def grab(url):
    if not url:
        return None
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-90:]
    p = CACHE / (key + ".jpg")
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                                   "Referer": "https://item.taobao.com/"})
        data = urllib.request.urlopen(req, timeout=20).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.save(p, quality=90)
        return im
    except Exception:
        return None


def grad_mag(gray: np.ndarray) -> np.ndarray:
    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    return gx + gy


def analyse(im: Image.Image) -> dict:
    im = im.convert("RGB")
    if max(im.size) > 600:
        im.thumbnail((600, 600), Image.LANCZOS)
    g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    e = grad_mag(g)

    bh, bw = max(2, int(h * 0.20)), max(2, int(w * 0.20))
    ch, cw = max(2, int(h * 0.60)), max(2, int(w * 0.60))
    y0, x0 = (h - ch) // 2, (w - cw) // 2

    edge_in = float(e[y0:y0 + ch, x0:x0 + cw].mean())
    mask = np.ones_like(e, dtype=bool)
    mask[bh:h - bh, bw:w - bw] = False
    edge_out = float(e[mask].mean()) if mask.any() else 0.0
    ratio = edge_out / max(edge_in, 1e-6)

    # 底部 18% 是否纯色条（促销长条）
    bot = g[int(h * 0.82):, :]
    bot_std = float(bot.std())
    bot_flat = bot_std < 14

    # 高饱和色块占比（促销条常用大红大黄）
    a = np.asarray(im.resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-8), 0)
    vivid = float(((sat > 0.55) & (mx > 0.45)).mean())

    return {"ratio": round(ratio, 3), "edge_in": round(edge_in, 2),
            "edge_out": round(edge_out, 2), "bot_flat": bot_flat,
            "bot_std": round(bot_std, 1), "vivid": round(vivid, 3)}


run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
rows = server.rows(
    """SELECT DISTINCT market_img_url u FROM yingd.selection_opportunities
       WHERE run_id=%s AND market_img_url IS NOT NULL""", (run,))
print(f"批次 {run}  市场款图 {len(rows)} 张")

res, fail = [], 0
for n, r in enumerate(rows, 1):
    im = grab(r["u"])
    if im is None:
        fail += 1
        continue
    d = analyse(im)
    d["u"] = r["u"]
    res.append(d)
    if n % 200 == 0:
        print(f"  {n}/{len(rows)}")

print(f"成功 {len(res)}  失败 {fail}\n")
json.dump(res, open("calibration/poster_stats.json", "w", encoding="utf-8"), ensure_ascii=False)

ratios = np.array([d["ratio"] for d in res])
vivids = np.array([d["vivid"] for d in res])
print("=== 四周/中心 边缘密度比 ===")
for q in (10, 25, 50, 75, 90, 95):
    print(f"  P{q}: {np.percentile(ratios, q):.2f}")
for t in (1.0, 1.1, 1.2, 1.3, 1.5, 2.0):
    n = int((ratios >= t).sum())
    print(f"  ratio >= {t:.1f}: {n} 张（{n/len(res)*100:.1f}%）")

print("\n=== 底部纯色条（促销长条）===")
nb = sum(1 for d in res if d["bot_flat"])
print(f"  有纯色底条：{nb} 张（{nb/len(res)*100:.1f}%）—— 这块可以直接裁掉")

print("\n=== 高饱和色块占比 ===")
for q in (50, 75, 90, 95):
    print(f"  P{q}: {np.percentile(vivids, q)*100:.1f}%")
for t in (0.10, 0.20, 0.30):
    n = int((vivids >= t).sum())
    print(f"  vivid >= {t:.2f}: {n} 张（{n/len(res)*100:.1f}%）")

# 综合判定
poster = [d for d in res if d["ratio"] >= 1.2 or (d["ratio"] >= 1.0 and d["vivid"] >= 0.15)]
print(f"\n=== 综合判为「海报/重营销图」：{len(poster)} 张（{len(poster)/len(res)*100:.1f}%）===")
print("抽样 8 张：")
for d in poster[:8]:
    print(f"  ratio {d['ratio']:.2f} vivid {d['vivid']*100:.0f}% botFlat={d['bot_flat']}  {d['u'][:80]}")

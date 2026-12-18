# -*- coding: utf-8 -*-
"""最终验收：新索引判「已有同款」的，抽图看是不是真同款

新索引 `clip-b16-square4-20261206`，四区方形 2×2 拼图，same_threshold=0.95，
预计「已有同款」从 582 降到 145。降下来的那批是「同结构不同款」（已验证：旧批次 9 条
铁同款 9/9 保留，453 条低分的被降级）。

现在要确认留下的 145 条里没有判错的。分三组抽：
    A  s1≥0.95 且 margin5≥0.02   孤立高分，最可信       抽 8
    B  s1∈[0.95,0.96) 且 margin5<0.02  贴线且一片模糊   抽 8   ← 最可疑
    C  s1≥0.975                  铁同款对照            抽 4

B 组是重点：分数刚过线、近邻间隔又小，如果 B 组也是真同款，说明阈值还能再放；
如果 B 组大量不同款，说明 0.95 还需要配合 margin 收紧。
"""
from __future__ import annotations

import io
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import yaml
import pymysql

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
        data = urllib.request.urlopen(req, timeout=25).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.save(p, quality=90)
        return im
    except Exception:
        return None


def font(sz):
    for n in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{n}", sz)
        except Exception:
            continue
    return ImageFont.load_default()


mat = np.load("image_index/vectors.npy")
keys = json.load(open("image_index/keys.json", encoding="utf-8"))
meta = json.load(open("image_index/meta.json", encoding="utf-8"))
print(f"索引 {meta.get('version')}  {mat.shape}")

idx = {"keys": keys, "vectors": mat, "meta": meta}
pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
own_idx = np.array([i for i, k in enumerate(keys) if k.get("source_type") == "ods"], dtype=np.int64)

hot = server.pick_market_hot(110, 1000)
located = [(r, pos[(r["source_type"], str(r["source_key"]))]) for r in hot
           if (r["source_type"], str(r["source_key"])) in pos]
print(f"爆款 {len(hot)} / 在索引 {len(located)}")

M = mat[[i for _, i in located]]
S = M @ mat[own_idx].T
s1 = S.max(axis=1)
top5 = -np.sort(np.partition(-S, 4, axis=1)[:, :5], axis=1)
margin = top5[:, 0] - top5[:, 4]
best = S.argmax(axis=1)

pool = {"A s1≥0.95 & margin≥0.02": [], "B s1∈[0.95,0.96) & margin<0.02": [],
        "C s1≥0.975": []}
for n, (r, _) in enumerate(located):
    item = (r, float(s1[n]), float(margin[n]), keys[own_idx[best[n]]])
    if s1[n] >= 0.975:
        pool["C s1≥0.975"].append(item)
    elif s1[n] >= 0.95 and margin[n] >= 0.02:
        pool["A s1≥0.95 & margin≥0.02"].append(item)
    elif 0.95 <= s1[n] < 0.96 and margin[n] < 0.02:
        pool["B s1∈[0.95,0.96) & margin<0.02"].append(item)

random.seed(20261206)
picks = {}
for k, v in pool.items():
    n = 4 if k.startswith("C") else 8
    picks[k] = random.sample(v, min(n, len(v))) if v else []
    print(f"  {k}: 池 {len(v)} 条，抽 {len(picks[k])}")

cell, pad, lab = 250, 8, 52
total = sum(len(v) for v in picks.values())
W = cell * 2 + pad * 3
H = total * (cell + lab) + 42 * len(picks)
canvas = Image.new("RGB", (W, H), (250, 248, 245))
d = ImageDraw.Draw(canvas)
f1, f2 = font(16), font(12)

y = 10
for title, items in picks.items():
    d.text((pad, y), f"{title}（{len(items)} 条）", fill=(20, 20, 20), font=f1)
    y += 26
    for r, sc, mg, ok in items:
        a = grab(r["img_url"])
        b = grab(ok.get("img_url"))
        for k2, im in enumerate((a, b)):
            xx = pad + k2 * (cell + pad)
            if im:
                im = im.copy()
                im.thumbnail((cell, cell), Image.LANCZOS)
                canvas.paste(im, (xx + (cell - im.size[0]) // 2, y + (cell - im.size[1]) // 2))
            d.rectangle((xx, y, xx + cell, y + cell), outline=(210, 208, 202))
        d.text((pad, y + cell + 2), f"{sc:.4f} m={mg:.4f} {str(r['shop_name'])[:9]}",
               fill=(150, 30, 30), font=f2)
        d.text((pad + cell + pad, y + cell + 2), "我店 " + str(ok.get("item_name") or "")[:22],
               fill=(70, 70, 70), font=f2)
        y += cell + lab
    y += 12

Path("shots").mkdir(exist_ok=True)
canvas.save("shots/new_index_check.png")
print("已存 shots/new_index_check.png", canvas.size)

for title, items in picks.items():
    print(f"\n[{title}]")
    for r, sc, mg, ok in items:
        print(f"  {sc:.4f} m={mg:.4f}")
        print(f"      市:  {str(r['title'])[:44]}")
        print(f"      我店:{str(ok.get('item_name'))[:44]}")

# -*- coding: utf-8 -*-
"""边界带抽查：0.92–0.93 这一段到底是真同款还是误判？

为什么要抽这一段：图分中位 0.9235，说明半个池子都压在 0.92 线上。
把 same_threshold 从 0.92 提到 0.93 会切掉 135 条现判同款——这 135 条必须亲眼看过
才知道是「误判被抓掉」还是「真同款被误杀」。

抽三带作对照：
    A 0.920–0.930  新阈值下会被降级为「相似款」  ← 关键
    B 0.930–0.945  新阈值下仍是同款
    C 0.975 以上   铁同款（应该有同模特/同文案）

输出最长带拼图，人眼看 A 带像不像同款。
"""
from __future__ import annotations

import io
import random
import re
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CACHE = Path("calibration/patch_cache")
CACHE.mkdir(parents=True, exist_ok=True)

import yaml  # noqa: E402
import pymysql  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
my = cfg["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)


def q(sql, args=()):
    with conn.cursor() as c:
        c.execute(sql, args)
        return c.fetchall()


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


def font(sz):
    for n in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{n}", sz)
        except Exception:
            continue
    return ImageFont.load_default()


run = q("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")[0]["run_id"]
print("批次", run)

BANDS = [
    ("A  0.920–0.930  新阈值 0.93 会被降级", 0.920, 0.930, 10),
    ("B  0.930–0.945  新阈值下仍是同款", 0.930, 0.945, 8),
    ("C  ≥0.975  铁同款对照", 0.975, 1.01, 4),
]

groups = []
for label, lo, hi, n in BANDS:
    rs = q("""SELECT market_shop_name, market_title, market_img_url,
                     own_best_title, own_best_img_url, own_best_score
              FROM yingd.selection_opportunities
              WHERE run_id=%s AND own_best_score>=%s AND own_best_score<%s
              ORDER BY own_best_score DESC""", (run, lo, hi))
    random.seed(20261206)
    if len(rs) > n:
        rs = random.sample(rs, n)
    groups.append((label, rs))
    print(f"{label}  候选 {len(rs)} 条")

cell, pad, lab = 250, 8, 50
total = sum(len(g[1]) for g in groups)
W = cell * 2 + pad * 3
H = total * (cell + lab) + 40 * len(groups)
canvas = Image.new("RGB", (W, H), (250, 248, 245))
d = ImageDraw.Draw(canvas)
f1, f2 = font(16), font(13)

y = 10
for label, items in groups:
    d.text((pad, y), label, fill=(20, 20, 20), font=f1)
    y += 26
    for r in items:
        a = grab(r.get("market_img_url"))
        b = grab(r.get("own_best_img_url"))
        for k, im in enumerate((a, b)):
            x = pad + k * (cell + pad)
            if im:
                im = im.copy()
                im.thumbnail((cell, cell), Image.LANCZOS)
                canvas.paste(im, (x + (cell - im.size[0]) // 2, y + (cell - im.size[1]) // 2))
            d.rectangle((x, y, x + cell, y + cell), outline=(210, 208, 202))
        d.text((pad, y + cell + 3), f"{float(r['own_best_score']):.4f} {str(r.get('market_shop_name'))[:10]}",
               fill=(150, 30, 30), font=f2)
        d.text((pad + cell + pad, y + cell + 3), "我店 " + str(r.get("own_best_title") or "-")[:24],
               fill=(70, 70, 70), font=f2)
        y += cell + lab
    y += 14

Path("shots").mkdir(exist_ok=True)
canvas.save("shots/boundary_check.png")
print("已存 shots/boundary_check.png", canvas.size)

for label, items in groups:
    print(f"\n[{label}]")
    for r in items:
        print(f"  {float(r['own_best_score']):.4f} 市:{str(r.get('market_title'))[:34]}")
        print(f"          我店:{str(r.get('own_best_title'))[:34]}")

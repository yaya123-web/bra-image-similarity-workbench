# -*- coding: utf-8 -*-
"""验证联合判据的边界：s1 在 0.92–0.96 但 margin5 大的，是不是真同款

上一轮 probe_margin 已确认：
    s1≥0.96 且 margin5≥0.03 → 24 条，看标题全是真同款
    s1≥0.96 但 margin5<0.015 → 12 条，全是跨品牌不同款（含用户标注的奶糖派那条）
真正没验的是中间那一片：**s1 只有 0.92–0.96，但 margin5 够大**（68 条）。
如果它们也是真同款，闸门可以放到 0.92；如果不是，闸门必须守 0.96。

抽 12 条看图 + 看标题，人工判定。
"""
from __future__ import annotations

import io
import json
import random
import re
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import yaml
import pymysql

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
my = cfg["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)


def q(sql, args=()):
    with conn.cursor() as c:
        c.execute(sql, args)
        return c.fetchall()


CACHE = Path("calibration/patch_cache")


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


rows = json.load(open("calibration/margin_probe.json", encoding="utf-8"))
run = q("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")[0]["run_id"]
db = q("""SELECT market_source_type t, market_source_key k, market_img_url, own_best_img_url,
                 market_shop_name, market_title, own_best_title, own_best_score
          FROM yingd.selection_opportunities WHERE run_id=%s""", (run,))
bmap = {(r["t"], str(r["k"])): r for r in db}

# margin_probe 的顺序与 db 顺序不同，重新按分数对齐：用 s1 与 own_best_score 联合匹配
by_score = {}
for r in db:
    by_score.setdefault(round(float(r["own_best_score"] or 0), 4), []).append(r)

for x in rows:
    x["db"] = by_score.get(round(x["s1"], 4), [None])[0]

mid = [x for x in rows if 0.92 <= x["s1"] < 0.96 and x["margin5"] >= 0.025 and x["db"]]
print(f"待验池 {len(mid)} 条")
random.seed(20261206)
pick = random.sample(mid, min(12, len(mid)))

cell, pad, lab = 250, 8, 56
W = cell * 2 + pad * 3
H = len(pick) * (cell + lab) + 50
canvas = Image.new("RGB", (W, H), (250, 248, 245))
d = ImageDraw.Draw(canvas)
f1, f2 = font(16), font(12)
d.text((pad, 8), f"边界带 s1∈[0.92,0.96) 且 margin5≥0.025 —— 抽 {len(pick)} 条判真假", fill=(20, 20, 20), font=f1)
y = 34
for x in pick:
    r = x["db"]
    a = grab(r.get("market_img_url"))
    b = grab(r.get("own_best_img_url"))
    for k, im in enumerate((a, b)):
        xx = pad + k * (cell + pad)
        if im:
            im = im.copy()
            im.thumbnail((cell, cell), Image.LANCZOS)
            canvas.paste(im, (xx + (cell - im.size[0]) // 2, y + (cell - im.size[1]) // 2))
        d.rectangle((xx, y, xx + cell, y + cell), outline=(210, 208, 202))
    d.text((pad, y + cell + 2), f"s1={x['s1']:.4f} m5={x['margin5']:.4f}",
           fill=(150, 30, 30), font=f2)
    d.text((pad, y + cell + 18), f"市:{str(r.get('market_title'))[:24]}", fill=(40, 40, 40), font=f2)
    d.text((pad + cell + pad, y + cell + 18), f"我店:{str(r.get('own_best_title'))[:24]}",
           fill=(40, 40, 40), font=f2)
    y += cell + lab

Path("shots").mkdir(exist_ok=True)
canvas.save("shots/margin_mid_check.png")
print("已存 shots/margin_mid_check.png", canvas.size)

print("\n--- 明细 ---")
for x in pick:
    r = x["db"]
    print(f"  s1={x['s1']:.4f} m5={x['margin5']:.4f} | {str(r.get('market_shop_name'))}")
    print(f"      市:  {str(r.get('market_title'))[:44]}")
    print(f"      我店:{str(r.get('own_best_title'))[:44]}")

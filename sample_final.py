# -*- coding: utf-8 -*-
"""验收新批次判定的「已有同款」——抽图看是否全为真同款

新批次 scan_20261206_140405：已有同款 65 / 可跟款 722 / 需开发 249。
65 条是「图分≥0.95 且近邻间隔≥0.02」双条件筛出来的，本脚本抽 12 条看图终审。
另外抽 8 条「similar 但分数很高（0.94 以上）」的，确认降级没降错。
"""
from __future__ import annotations

import io
import random
import re
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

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


run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
print("批次", run)

same = server.rows("""SELECT market_shop_name, market_title, market_img_url,
                             own_best_title, own_best_img_url, own_best_score, own_near_n
                      FROM yingd.selection_opportunities
                      WHERE run_id=%s AND opportunity_type='already_covered'
                      ORDER BY own_best_score DESC""", (run,))
print(f"已有同款 {len(same)} 条，分数 {same[-1]['own_best_score']:.4f} ~ {same[0]['own_best_score']:.4f}")

downgraded = server.rows("""SELECT market_shop_name, market_title, market_img_url,
                                   own_best_title, own_best_img_url, own_best_score, own_near_n
                            FROM yingd.selection_opportunities
                            WHERE run_id=%s AND match_level='similar' AND own_best_score>=0.94
                            ORDER BY own_best_score DESC""", (run,))
print(f"降级但分数≥0.94 的 {len(downgraded)} 条")

random.seed(20261206)
picks = [("已有同款（全量 65 条）抽 12", random.sample(same, min(12, len(same))))]
if downgraded:
    picks.append(("降级为相似款但分数≥0.94 抽 8", random.sample(downgraded, min(8, len(downgraded)))))

cell, pad, lab = 250, 8, 52
total = sum(len(v) for v in picks)
W = cell * 2 + pad * 3
H = total * (cell + lab) + 44 * len(picks)
canvas = Image.new("RGB", (W, H), (250, 248, 245))
d = ImageDraw.Draw(canvas)
f1, f2 = font(16), font(12)

y = 10
for title, items in picks:
    d.text((pad, y), f"{title}（{len(items)} 条）", fill=(20, 20, 20), font=f1)
    y += 26
    for r in items:
        a = grab(r.get("market_img_url"))
        b = grab(r.get("own_best_img_url"))
        for k, im in enumerate((a, b)):
            xx = pad + k * (cell + pad)
            if im:
                im = im.copy()
                im.thumbnail((cell, cell), Image.LANCZOS)
                canvas.paste(im, (xx + (cell - im.size[0]) // 2, y + (cell - im.size[1]) // 2))
            d.rectangle((xx, y, xx + cell, y + cell), outline=(210, 208, 202))
        d.text((pad, y + cell + 2), f"{float(r['own_best_score']):.4f} near={r.get('own_near_n')} "
                                    f"{str(r.get('market_shop_name'))[:8]}",
               fill=(150, 30, 30), font=f2)
        d.text((pad + cell + pad, y + cell + 2), "我店 " + str(r.get("own_best_title") or "")[:22],
               fill=(70, 70, 70), font=f2)
        y += cell + lab
    y += 12

Path("shots").mkdir(exist_ok=True)
canvas.save("shots/final_check.png")
print("已存 shots/final_check.png", canvas.size)

for title, items in picks:
    print(f"\n[{title}]")
    for r in items:
        print(f"  {float(r['own_best_score']):.4f} near={r.get('own_near_n')}")
        print(f"      市:  {str(r.get('market_title'))[:46]}")
        print(f"      我店:{str(r.get('own_best_title'))[:46]}")

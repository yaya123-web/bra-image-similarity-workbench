# -*- coding: utf-8 -*-
"""抽几对「市场款 vs 我店最像的款」拼成一张图，用来肉眼校准图分到底多少才叫"像"。

输出 shots/pairs.png，左边市场款、右边我店最像的款，上方标图分。
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pymysql
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mysql"]

# 分档取值，看不同分数段的实际观感
BUCKETS = [(0.82, 0.86), (0.78, 0.82), (0.72, 0.78)]
PER = 2
CELL = 340


def conn():
    return pymysql.connect(host=cfg["host"], port=int(cfg["port"]), user=cfg["user"],
                           password=cfg["password"], db="yingd", charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor)


def fetch_pairs():
    cn = conn()
    c = cn.cursor()
    c.execute("SELECT MAX(run_id) r FROM yingd.selection_opportunities")
    run = c.fetchone()["r"]
    out = []
    for lo, hi in BUCKETS:
        c.execute(
            """SELECT market_title, market_img_url, own_best_title, own_best_img_url, own_best_score
               FROM yingd.selection_opportunities
               WHERE run_id=%s AND own_best_score >= %s AND own_best_score < %s
                 AND market_img_url IS NOT NULL AND own_best_img_url IS NOT NULL
               ORDER BY RAND() LIMIT %s""",
            (run, lo, hi, PER))
        for r in c.fetchall():
            r["bucket"] = f"{lo:.2f}-{hi:.2f}"
            out.append(r)
    return run, out


def load_img(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, 0, (w - s) // 2 + s, s)).resize((CELL, CELL), Image.LANCZOS)
        return im
    except Exception:
        return None


def main():
    run, pairs = fetch_pairs()
    if not pairs:
        print("没取到数据")
        return
    rows = len(pairs)
    W, H = CELL * 2 + 24, CELL + 46
    canvas = Image.new("RGB", (W, H * rows + 16), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    ok = 0
    for i, p in enumerate(pairs):
        y = 16 + i * H
        a = load_img(p["market_img_url"])
        b = load_img(p["own_best_img_url"])
        if a is None or b is None:
            continue
        canvas.paste(a, (8, y + 26))
        canvas.paste(b, (CELL + 16, y + 26))
        draw.text((8, y + 6), f"#{i+1}  market  score={float(p['own_best_score']):.4f}  [{p['bucket']}]", fill="#c0392b")
        draw.text((CELL + 16, y + 6), f"own shop  ({(p['own_best_title'] or '')[:26]})", fill="#2c3e50")
        draw.text((8, y + 26 + CELL + 2), (p["market_title"] or "")[:34], fill="#7f8c8d")
        ok += 1
    out = ROOT / "shots" / "pairs.png"
    canvas.save(out, quality=92)
    print(f"拼好 {ok} 对 -> {out}  ({canvas.size[0]}x{canvas.size[1]})")
    for i, p in enumerate(pairs):
        print(f"  #{i+1} {p['bucket']} {float(p['own_best_score']):.4f} | 市场: {(p['market_title'] or '')[:24]}")
        print(f"      我店: {(p['own_best_title'] or '')[:24]}")


if __name__ == "__main__":
    main()

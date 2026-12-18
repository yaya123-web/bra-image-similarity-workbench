# -*- coding: utf-8 -*-
"""抽真实结果拼图核对：0.92 判的「已有同款」到底是不是真同款。

校准集只有 27 对，必须看线上真实数据。这里按最新扫描批次抽：
    已有同款 8 条（验证 0.92 有没有误报）
    相似款   6 条（验证 0.84–0.92 该不该算「相似」）
输出一张对比图，人工看。
"""
from __future__ import annotations

import io
import os
import random
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, '.')
import server  # noqa: E402

server._conn.set(server._new_conn())

CACHE = Path("calibration/patch_cache")
CACHE.mkdir(parents=True, exist_ok=True)


def grab(url):
    if not url:
        return None
    import re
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


def main():
    run = server.scalar("""SELECT run_id FROM yingd.selection_opportunities
                           ORDER BY id DESC LIMIT 1""")
    print("批次", run)

    def pick(t, n):
        return server.rows(
            """SELECT market_item_id, market_shop_name, market_title, market_img_url,
                      own_best_source_key, own_best_item_id, own_best_title,
                      own_best_img_url, own_best_score, match_level
               FROM yingd.selection_opportunities
               WHERE run_id=%s AND opportunity_type=%s
               ORDER BY own_best_score DESC LIMIT 300""", (run, t))[:n]

    groups = [("已有同款 ≥0.92", pick("already_covered", 10), "same"),
              ("相似款 0.84–0.92", pick("blank_can_follow", 8), "similar")]

    cell, pad, lab = 230, 8, 46
    rows_total = sum(len(g[1]) for g in groups)
    W = cell * 2 + pad * 3
    H = rows_total * (cell + lab) + 20
    canvas = Image.new("RGB", (W, H), (250, 248, 245))
    d = ImageDraw.Draw(canvas)
    f1, f2 = font(15), font(13)

    y = 10
    for title, items, kind in groups:
        d.text((pad, y), f"{title}（{len(items)} 条）", fill=(20, 20, 20), font=f1)
        y += 22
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
            sc = r.get("own_best_score")
            d.text((pad, y + cell + 2), f"{sc:.3f}  {str(r.get('market_shop_name'))[:12]}",
                   fill=(150, 30, 30) if kind == "same" else (30, 90, 60), font=f2)
            d.text((pad + cell + pad, y + cell + 2),
                   f"我店 {str(r.get('own_best_title') or r.get('own_best_item_id') or '-')[:22]}",
                   fill=(70, 70, 70), font=f2)
            y += cell + lab

    canvas.save("shots/real_check.png")
    print(f"已存 shots/real_check.png  尺寸 {canvas.size}")

    print("\n--- 明细 ---")
    for title, items, kind in groups:
        print(f"\n[{title}]")
        for r in items:
            print(f"  {r['own_best_score']:.4f} {str(r.get('market_shop_name'))[:10]:12s} "
                  f"市:{str(r.get('market_title'))[:26]}")
            print(f"         我店:{str(r.get('own_best_title') or r.get('own_best_item_id'))[:40]}")


if __name__ == "__main__":
    main()

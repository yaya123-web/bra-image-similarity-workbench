# -*- coding: utf-8 -*-
"""把可疑的 8 对拼成一张对比图，人眼判真假

上一轮发现：四区独立编码后，真同款对照组降到 0.9237–0.9487，
而三条「存疑」还在 0.9501–0.9554 —— 分数上真同款反而更低，必须看图定性。
"""
from __future__ import annotations

import io
import re
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

CACHE = Path("calibration/patch_cache")

ZONE = {
    "都市丽人女童": ("%都市丽人%女童%", 0.9501),
    "婷美初中高中": ("%婷美%初中高中%", 0.9554),
    "草本初色乳胶": ("%草本初色%乳胶%", 0.9166),
    "都市丽人蕾丝": ("%都市丽人%蕾丝%", 0.9539),
    "草本初色粉底液": ("%草本初色%粉底液%", 0.8992),
    "【对照】猫人粉底液细肩带": ("%猫人粉底液隐形内衣女细肩带%", 0.9267),
    "【对照】猫人前扣抹胸": ("%猫人前扣抹胸%", 0.9237),
    "【对照】猫人本命年": ("%猫人%本命年%送礼%", 0.9487),
}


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


items = []
for tag, (kw, score) in ZONE.items():
    r = server.one("""SELECT market_img_url a, market_title mt, own_best_img_url b, own_best_title ot,
                             own_best_score s
                      FROM yingd.selection_opportunities
                      WHERE run_id='scan_20261206_163611' AND market_title LIKE %s
                      ORDER BY own_best_score DESC LIMIT 1""", (kw,))
    if r:
        items.append((tag, score, r))
print(f"取到 {len(items)} 对")

cell, pad, lab = 300, 10, 66
W = cell * 2 + pad * 3
H = len(items) * (cell + lab) + 44
canvas = Image.new("RGB", (W, H), (250, 248, 245))
d = ImageDraw.Draw(canvas)
f1, f2 = font(17), font(12)
d.text((pad, 10), "左=市场款  右=我店款（仅猫人官旗）  数字=四区独立编码分数", fill=(20, 20, 20), font=f1)

y = 40
for tag, score, r in items:
    a = grab(r["a"])
    b = grab(r["b"])
    for k, im in enumerate((a, b)):
        x = pad + k * (cell + pad)
        if im:
            im = im.copy()
            im.thumbnail((cell, cell), Image.LANCZOS)
            canvas.paste(im, (x + (cell - im.size[0]) // 2, y + (cell - im.size[1]) // 2))
        d.rectangle((x, y, x + cell, y + cell), outline=(210, 208, 202))
    d.text((pad, y + cell + 2), f"{tag}  {score:.4f}  原库分 {float(r['s']):.4f}",
           fill=(150, 30, 30), font=f2)
    d.text((pad, y + cell + 20), f"市: {str(r['mt'])[:42]}", fill=(50, 50, 50), font=f2)
    d.text((pad, y + cell + 36), f"店: {str(r['ot'])[:42]}", fill=(50, 50, 50), font=f2)
    y += cell + lab

Path("shots").mkdir(exist_ok=True)
canvas.save("shots/suspect_pairs.png")
print("已存 shots/suspect_pairs.png", canvas.size)

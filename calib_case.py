# -*- coding: utf-8 -*-
"""单条验证：用户指出的「96% 但明显不像」那一条，各编码方案分别给多少分

记录（scan_20261206_140405）：
    市场：俞兆林官方旗舰店  无痕内衣女大胸显小胸聚拢收副乳显大防下垂无钢圈2026新款文胸罩
    我店：1075624040426    古今内衣女小胸聚拢显大无痕上托收割乳软支撑防下垂钢圈文胸罩
    现有索引分 0.9608（页面显示 96.0%）

肉眼判断：一个主打「大胸显小 + 无钢圈 + V型波边」，一个主打「小胸聚拢显大 + 钢圈 + 竖向纹理」，
肩带宽度、杯面纹理、杯型都不一致 —— 应当判为不同款。

比较：
    OLD  线上现有索引口径（肩带 0.10-0.44 / 罩杯 0.28-0.76 / 下扒 0.55-0.84 / 前中 0.26-0.62）
    NEW  实验里收窄后的拼图口径
    B    四区分别满分辨率编码取均值
    D    五区（加纹理）均值
    E    五区加权
"""
from __future__ import annotations

import io
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from transformers import ChineseCLIPModel, ChineseCLIPProcessor  # noqa: E402

MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
CACHE = Path("calibration/patch_cache")

OLD = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.26, 0.62, 0.32, 0.68),
}
NEW = {
    "肩带": (0.05, 0.34, 0.16, 0.84),
    "罩杯": (0.30, 0.68, 0.16, 0.84),
    "下扒": (0.58, 0.80, 0.20, 0.80),
    "前中": (0.30, 0.62, 0.34, 0.66),
    "纹理": (0.34, 0.62, 0.24, 0.76),
}

UA = "https://img.alicdn.com/bao/uploaded/i2/2222202050567/O1CN01Sur6OJ5MxsI2vH2e_!!46"
MKT = "https://g-search3.alicdn.com/img/bao/uploaded/i4/i4/485735498/O1CN01VdAdSg1qU8hm"

# 数据库里的完整 URL 可能被截断显示，这里按前缀补全时直接从库里取
import sys  # noqa: E402
sys.path.insert(0, ".")
import server  # noqa: E402
server._conn.set(server._new_conn())
row = server.one("""SELECT market_img_url a, own_best_img_url b FROM yingd.selection_opportunities
                    WHERE run_id=%s AND own_best_source_key=%s AND market_shop_name LIKE %s""",
                 ("scan_20261206_140405", "1075624040426", "%俞兆林%"))
if not row:
    raise SystemExit("没找到这条记录")
A_URL, B_URL = row["a"], row["b"]
print("市场图:", A_URL[:90])
print("我店图:", B_URL[:90])


def grab(url):
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-90:]
    p = CACHE / (key + ".jpg")
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                               "Referer": "https://item.taobao.com/"})
    data = urllib.request.urlopen(req, timeout=25).read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.save(p, quality=90)
    return im


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(im):
    im = im.convert("RGB")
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
        im = im.crop((max(0, left - mx), max(0, top - my), min(w, right + mx), min(h, bottom + my)))
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.LANCZOS)
    return strip_caption(im)


def collage(im, regs, names, side=336):
    w, h = im.size
    cells = []
    for n in names:
        y1, y2, x1, x2 = regs[n]
        c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        cells.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    canvas = Image.new("RGB", (side * 2, side * ((len(cells) + 1) // 2)), (255, 255, 255))
    for k, c in enumerate(cells):
        canvas.paste(c, ((k % 2) * side, (k // 2) * side))
    return canvas


def region_crop(im, regs, name):
    w, h = im.size
    y1, y2, x1, x2 = regs[name]
    return im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))


print("加载模型…")
model = ChineseCLIPModel.from_pretrained(MODEL_NAME).eval()
proc = ChineseCLIPProcessor.from_pretrained(MODEL_NAME)
import torch  # noqa: E402


def enc(images):
    with torch.no_grad():
        inp = proc(images=images, return_tensors="pt")
        v = model.vision_model(pixel_values=inp["pixel_values"])
        f = model.visual_projection(v.pooler_output)
        f = f / f.norm(p=2, dim=-1, keepdim=True)
    return f.numpy().astype("float32")


a, b = prepare(grab(A_URL)), prepare(grab(B_URL))
a.save("shots/case_market.png")
b.save("shots/case_own.png")

print(f"\n{'方案':<28}{'分数':>8}")
four = ["肩带", "罩杯", "下扒", "前中"]
five = four + ["纹理"]

for tag, regs in (("OLD 线上现有口径（横排→2×2方图）", OLD), ("NEW 收窄后的拼图口径", NEW)):
    va = enc([collage(a, regs, four)])[0]
    vb = enc([collage(b, regs, four)])[0]
    print(f"{tag:<28}{float(np.dot(va, vb)):>8.4f}")

sub = {}
for n in five:
    va = enc([region_crop(a, NEW, n)])[0]
    vb = enc([region_crop(b, NEW, n)])[0]
    sub[n] = float(np.dot(va, vb))
print("\n各区单独分（NEW 口径，每区满分辨率 224×224）:")
for n, s in sub.items():
    print(f"  {n:<6}{s:>8.4f}")

print(f"\n{'B 四区均值':<28}{np.mean([sub[n] for n in four]):>8.4f}")
print(f"{'D 五区均值':<28}{np.mean([sub[n] for n in five]):>8.4f}")
W = {"肩带": 0.30, "罩杯": 0.30, "下扒": 0.15, "前中": 0.10, "纹理": 0.15}
print(f"{'E 五区加权':<28}{sum(sub[n] * W[n] for n in five):>8.4f}")
print(f"{'C 最小分(硬否决)':<28}{min(sub[n] for n in four):>8.4f}")

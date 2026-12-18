# -*- coding: utf-8 -*-
"""在运营标注的 10 张图（5 组）上验证「方形 2×2」布局，并比较三区 / 三区+前中 / 三区+杯口

为什么重做这个实验
------------------
calib_layout 用线上真实边界带证明：三区横排会被 CLIP 非等比压扁（840×336 → 224×224，
横向压 3.75×），换成方形 2×2 后「不同款中位」从 0.9385 降到 0.8811，间隔翻倍。
但那是真实数据，还需要在运营亲口标注的金标准上确认一遍——这 5 组是全对才敢上线。

同时回答一个尚未定论的问题：用户要求「从肩带还有杯形状设计去判断」，
那么在方形布局下加「前中」区（看前中扣/系带）或「杯口」区（看 U 杯还是 V 杯）值不值。

方案
----
    B3   肩带 / 罩杯 / 下扒            3 格 + 1 白格
    B4q  肩带 / 罩杯 / 下扒 / 前中      4 格填满
    B4k  肩带 / 罩杯 / 下扒 / 杯口      4 格填满
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from transformers import ChineseCLIPModel, ChineseCLIPProcessor  # noqa: E402

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")

IMGS = [
    CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",
    CLIPDIR / "clipboard-2026-12-06T05-03-00-679Z-cdc6e74e.jpg",
    CLIPDIR / "clipboard-2026-12-06T05-03-00-680Z-0716f6c7.jpg",
    CLIPDIR / "clipboard-2026-12-06T05-03-00-681Z-f540079b.jpg",
    CLIPDIR / "clipboard-2026-12-06T05-03-00-682Z-ba81558e.jpg",
]
NAMES = ["猫人2件装A", "猫人2件装B", "猫人灰三角", "都市丽人波浪", "粉底液平铺",
         "猫人针织平铺", "草本初色抹胸", "古今细吊带", "奶糖派睡眠", "猫人哺乳"]
LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0, (6, 7): 0, (8, 9): 0}

ZONES = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.26, 0.62, 0.32, 0.68),
    "杯口": (0.30, 0.54, 0.18, 0.82),
}
SCHEMES = {
    "B3  肩带+罩杯+下扒": ["肩带", "罩杯", "下扒"],
    "B4q 三区+前中": ["肩带", "罩杯", "下扒", "前中"],
    "B4k 三区+杯口": ["肩带", "罩杯", "下扒", "杯口"],
}


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(path):
    im = Image.open(path).convert("RGB")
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
    return im


def collage_square(im, zones, side=336):
    im = strip_caption(im)
    w, h = im.size
    cells = []
    for name in zones:
        y1, y2, x1, x2 = ZONES[name]
        c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        cells.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    canvas = Image.new("RGB", (side * 2, side * 2), (255, 255, 255))
    for k, c in enumerate(cells):
        canvas.paste(c, ((k % 2) * side, (k // 2) * side))
    return canvas


print("加载模型…")
model = ChineseCLIPModel.from_pretrained(MODEL).eval()
proc = ChineseCLIPProcessor.from_pretrained(MODEL)


def encode(images):
    import torch
    with torch.no_grad():
        inputs = proc(images=images, return_tensors="pt")
        vision = model.vision_model(pixel_values=inputs["pixel_values"])
        feat = model.visual_projection(vision.pooler_output)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.numpy().astype("float32")


base = [prepare(p) for p in IMGS]
print(f"图 {len(base)} 张")

for sname, zones in SCHEMES.items():
    vecs = encode([collage_square(im, zones) for im in base])
    print(f"\n===== {sname} =====")
    ok = 0
    pos_scores, neg_scores = [], []
    for (i, j), lab in LABELS.items():
        s = float(np.dot(vecs[i], vecs[j]))
        good = (s >= 0.95) == bool(lab)
        ok += good
        (pos_scores if lab else neg_scores).append(s)
        mark = "✔" if good else "✘ 错判"
        print(f"  {NAMES[i]:<14}-{NAMES[j]:<14} 真实={'同款' if lab else '不同款'} "
              f"{s:.4f}  {mark}")
    p, n = np.array(pos_scores), np.array(neg_scores)
    print(f"  → 判对 {ok}/5   同款 {p.min():.4f}   最高不同款 {n.max():.4f}   "
          f"间隔 {p.min() - n.max():+.4f}")

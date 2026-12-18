# -*- coding: utf-8 -*-
"""用户说「能明显看出来有些都不是同一个款」——把当前判同款里最可疑的几条单独测

当前批次 scan_20261206_163611（仅猫人官旗口径）判了 51 条「已有同款」。
其中这几条看图/看标题明显不像：

    0.9766  都市丽人女童内衣…12岁少女  ↔ 猫人少女内衣初高中生女大童…（女童 vs 少女）
    0.9740  婷美初中高中生少女文胸…    ↔ 猫人少女内衣二三阶段运动防震女童
    0.9670  草本初色裸感乳胶杯垫…      ↔ 螺纹无痕聚拢3D立体杯果冻胶…
    0.9665  都市丽人小胸mm聚拢…蕾丝    ↔ 猫人蕾丝内衣女聚拢小胸显大甜美
    0.9816  草本初色小胸聚拢显大粉底液  ↔ 猫人内衣小胸聚拢显大收副乳粉底液

对照（这几条标题几乎逐字一致，应当保持同款）：
    0.9632  猫人粉底液隐形内衣女细肩带  ↔ 猫人粉底液隐形内衣女细肩带
    0.9728  猫人前扣抹胸粉底液内衣      ↔ 猫人前扣抹胸内衣
    0.9892  猫人红色内衣女小胸聚拢结婚  ↔ 猫人本命年内衣女士小胸聚拢结婚

分别用两种口径算：
    拼图（线上现用，每格 112×112）
    四区独立编码取均值（待上线，每区 224×224）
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

import sys  # noqa: E402
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
CACHE = Path("calibration/patch_cache")

PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.30, 0.62, 0.34, 0.66),
}
SIDE = 224

CASES = [
    ("都市丽人女童", "%都市丽人%女童%", "猫人少女内衣初高中", "%猫人少女内衣初高中%"),
    ("婷美初中高中", "%婷美%初中高中%", "猫人二三阶段", "%二三阶段%运动防震%"),
    ("草本初色乳胶", "%草本初色%乳胶%", "螺纹3D果冻", "%螺纹%果冻%"),
    ("都市丽人蕾丝", "%都市丽人%蕾丝%", "猫人蕾丝甜美", "%猫人蕾丝%甜美%"),
    ("草本初色粉底液", "%草本初色%粉底液%", "猫人粉底液收副乳", "%小胸聚拢显大收副乳粉底液%"),
    ("【对照】猫人粉底液细肩带", "%猫人粉底液隐形内衣女细肩带%", "猫人粉底液细肩带", "%猫人粉底液隐形内衣女细肩带%"),
    ("【对照】猫人前扣抹胸", "%猫人前扣抹胸%", "猫人前扣抹胸", "%猫人前扣抹胸%"),
    ("【对照】猫人本命年", "%猫人%本命年%送礼%", "猫人本命年", "%猫人本命年内衣女士%"),
]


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


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(src):
    im = (Image.open(io.BytesIO(src)) if isinstance(src, (bytes, bytearray)) else src).convert("RGB")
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


def crops(im):
    w, h = im.size
    out = []
    for y1, y2, x1, x2 in PARTS.values():
        box = (int(w * x1), int(h * y1), int(w * x2), int(h * y2))
        if box[2] - box[0] < 32 or box[3] - box[1] < 32:
            out.append(im.resize((SIDE, SIDE), Image.LANCZOS))
            continue
        c = im.crop(box)
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        out.append(c.crop((ox, oy, ox + s, oy + s)).resize((SIDE, SIDE), Image.LANCZOS))
    return out


def collage(im, side=336):
    cs = crops(im)
    canvas = Image.new("RGB", (side * 2, side * 2), (255, 255, 255))
    for k, c in enumerate(cs):
        canvas.paste(c.resize((side, side), Image.LANCZOS), ((k % 2) * side, (k // 2) * side))
    return canvas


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


pairs = []
for tag, mkw, olabel, okw in CASES:
    m = server.one("""SELECT market_img_url, market_title, own_best_img_url, own_best_title, own_best_score
                      FROM yingd.selection_opportunities
                      WHERE run_id='scan_20261206_163611' AND market_title LIKE %s
                      ORDER BY own_best_score DESC LIMIT 1""", (mkw,))
    if not m:
        print(f"  [跳过] {tag}：市场款没找到")
        continue
    pairs.append((tag, m))
    print(f"  {tag}: {float(m['own_best_score']):.4f} | {str(m['market_title'])[:26]}")

print(f"\n共 {len(pairs)} 对\n")
print(f"{'案例':<22}{'线上拼图':>10}{'四区独立':>10}{'变化':>9}")
rows = []
for tag, m in pairs:
    a = grab(m["market_img_url"])
    b = grab(m["own_best_img_url"])
    if a is None or b is None:
        print(f"{tag:<22}{'图片缺失':>10}")
        continue
    a, b = prepare(a), prepare(b)
    va, vb = enc([collage(a)])[0], enc([collage(b)])[0]
    s_collage = float(np.dot(va, vb))
    ca, cb = enc(crops(a)), enc(crops(b))
    s_zone = float(np.mean([float(np.dot(ca[i], cb[i])) for i in range(len(PARTS))]))
    old = float(m["own_best_score"])
    rows.append((tag, old, s_zone))
    print(f"{tag:<22}{old:>10.4f}{s_zone:>10.4f}{s_zone - old:>+9.4f}")

print("\n（第一列是库里存的分，第二列是新编码现算的分）")

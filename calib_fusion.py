# -*- coding: utf-8 -*-
"""融合验证：结构分（CLIP 四区）+ 纹理分（LBP）能不能把「96% 但不像」压下去

上一轮结论：
    LBP 纹理  AUC 0.9964（同款中位 0.9681 / 不同款 0.8734）
    HSV 颜色  AUC 0.9000，且会拖累融合 —— 因为同款不同色、光照差异都会拉低颜色相似度
    俞兆林那条「CLIP 0.96 但不同款」的纹理分只有 0.8115，纹理一眼看穿

本脚本把两路分数对齐到同一批样本上，测融合权重，重点看：
    1. 俞兆林那条融合后能不能掉到阈值下
    2. 14 条真同款会不会被误杀
    3. 运营标注的 4 组不同款能不能压住
"""
from __future__ import annotations

import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from transformers import ChineseCLIPModel, ChineseCLIPProcessor  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
CACHE = Path("calibration/patch_cache")
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")

PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.30, 0.62, 0.34, 0.66),
}
SIDE = 224

_LBP_OFF = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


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
    st = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(st, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(src):
    if isinstance(src, (bytes, bytearray)):
        im = Image.open(io.BytesIO(src))
    elif isinstance(src, (str, Path)):
        im = Image.open(src)
    else:
        im = src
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


def region(im, name, size=128):
    w, h = im.size
    y1, y2, x1, x2 = PARTS[name]
    return im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2))).resize((size, size), Image.BILINEAR)


def crops224(im):
    w, h = im.size
    out = []
    for y1, y2, x1, x2 in PARTS.values():
        box = (int(w * x1), int(h * y1), int(w * x2), int(h * y2))
        if box[2] - box[0] < 32 or box[3] - box[1] < 32:
            out.append(im.resize((SIDE, SIDE), Image.LANCZOS)); continue
        c = im.crop(box)
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        out.append(c.crop((ox, oy, ox + s, oy + s)).resize((SIDE, SIDE), Image.LANCZOS))
    return out


def lbp_hist(im, bins=32):
    g = np.asarray(im.convert("L"), dtype=np.int16)
    h, w = g.shape
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.int32)
    for i, (dy, dx) in enumerate(_LBP_OFF):
        code |= (g[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] >= c).astype(np.int32) << i
    bits = ((code[:, :, None] >> np.arange(8)) & 1).astype(np.int8)
    trans = np.abs(np.diff(np.concatenate([bits, bits[:, :, :1]], axis=2), axis=2)).sum(axis=2)
    uni = np.where(trans <= 2, code, 256)
    hist, _ = np.histogram(uni, bins=bins, range=(0, 257))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def tex_sim(a, b):
    return float(np.minimum(lbp_hist(region(a, "罩杯")), lbp_hist(region(b, "罩杯"))).sum())


print("加载 CLIP…")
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


def clip_sim(a, b):
    va, vb = enc(crops224(a)), enc(crops224(b))
    return float(np.mean([float(np.dot(va[i], vb[i])) for i in range(len(PARTS))]))


run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")

CASES = []
# 正：最新批次的 14 条疑似同款（已逐组看图确认）
for r in server.rows("""SELECT market_img_url a, own_best_img_url b, market_title mt
                        FROM yingd.selection_opportunities
                        WHERE run_id=%s AND opportunity_type='already_covered'""", (run,)):
    CASES.append(("同款", r["a"], r["b"], str(r["mt"])[:28], None))

# 负：运营标注的 4 组
ANNO = [
    ("猫人灰三角-都市丽人波浪", "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
     "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg"),
    ("粉底液平铺-猫人针织平铺", "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
     "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg"),
    ("草本初色抹胸-古今细吊带", "clipboard-2026-12-06T05-03-00-679Z-cdc6e74e.jpg",
     "clipboard-2026-12-06T05-03-00-680Z-0716f6c7.jpg"),
    ("奶糖派睡眠-猫人哺乳", "clipboard-2026-12-06T05-03-00-681Z-f540079b.jpg",
     "clipboard-2026-12-06T05-03-00-682Z-ba81558e.jpg"),
]
for tag, fa, fb in ANNO:
    pa, pb = CLIPDIR / fa, CLIPDIR / fb
    if pa.exists() and pb.exists():
        CASES.append(("不同款", pa, pb, tag, None))

# 负：俞兆林那条（CLIP 0.96 但运营说不像）
hard = server.one("""SELECT market_img_url a, own_best_img_url b, own_best_score s, market_title mt
                     FROM yingd.selection_opportunities
                     WHERE own_best_source_key='1075624040426' AND market_shop_name LIKE %s
                     ORDER BY id DESC LIMIT 1""", ("%俞兆林%",))
if hard:
    CASES.append(("不同款", hard["a"], hard["b"], "俞兆林96%那条", float(hard["s"])))

# 负：线上低分抽样
for r in server.rows("""SELECT market_img_url a, own_best_img_url b, market_title mt
                        FROM yingd.selection_opportunities
                        WHERE run_id=%s AND own_best_score < 0.86 ORDER BY RAND() LIMIT 10""", (run,)):
    CASES.append(("不同款", r["a"], r["b"], "线上低分:" + str(r["mt"])[:14], None))

print(f"共 {len(CASES)} 对，算分中…\n")
res = []
for label, ua, ub, tag, known in CASES:
    a = ua if isinstance(ua, Path) else grab(ua)
    b = ub if isinstance(ub, Path) else grab(ub)
    if a is None or b is None:
        print(f"  [跳过] {tag}")
        continue
    a, b = prepare(a), prepare(b)
    cs = clip_sim(a, b) if known is None else known
    ts = tex_sim(a, b)
    res.append({"label": label, "tag": tag, "clip": cs, "tex": ts})
    print(f"  {label:<5}{tag[:22]:<24} clip {cs:.4f}  tex {ts:.4f}")

json.dump(res, open("calibration/fusion_probe.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

pos = [r for r in res if r["label"] == "同款"]
neg = [r for r in res if r["label"] != "同款"]


def auc(p, n):
    allv = np.concatenate([p, n])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


print(f"\n{'权重(结构:纹理)':<20}{'同款min':>9}{'不同款max':>10}{'间隔':>9}{'AUC':>8}")
best = None
for w in np.arange(0.0, 1.01, 0.1):
    p = np.array([w * r["clip"] + (1 - w) * r["tex"] for r in pos])
    n = np.array([w * r["clip"] + (1 - w) * r["tex"] for r in neg])
    a = auc(p, n)
    gap = p.min() - n.max()
    print(f"{w:.1f} : {1-w:.1f}{'':<12}{p.min():>9.4f}{n.max():>10.4f}{gap:>+9.4f}{a:>8.4f}")
    if best is None or a > best[1]:
        best = (w, a, gap)
print(f"\n最优权重 结构 {best[0]:.1f} : 纹理 {1-best[0]:.1f}   AUC {best[1]:.4f}  同款min-不同款max {best[2]:+.4f}")

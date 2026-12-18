# -*- coding: utf-8 -*-
"""模型对撞：DINOv2 vs 现有 Chinese-CLIP 四区编码

用户 2026-12-08 要求换 DINOv2 做细粒度视觉对比。
但重建索引要 2–3 小时，先在金标准上验证有没有收益——没收益就不值得重建。

金标准：运营 2026-12-07 亲手判过的 23 条（14 同款 / 9 不同款）
         + 他后来指出的「草本初色米色 vs 猫人深棕」那条。

对比的方案：
    A 现有：Chinese-CLIP 四区各自 224 编码 → 四区点积均值（线上口径）
    B DINOv2 整图 256
    C DINOv2 四区各自 256 → 四区点积均值
    D DINOv2 四区取最小分（硬否决）
    E CLIP 四区 + DINOv2 四区 加权融合

指标：同款最低分 / 不同款最高分 / 间隔 / AUC。间隔为正才分得开。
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

from transformers import ChineseCLIPModel, ChineseCLIPProcessor, Dinov2Model, AutoImageProcessor  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())

CLIP_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
DINO_NAME = "facebook/dinov2-base"
CACHE = Path("calibration/patch_cache")
CACHE.mkdir(parents=True, exist_ok=True)

PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.30, 0.62, 0.34, 0.66),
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


def crops(im, side):
    w, h = im.size
    out = []
    for y1, y2, x1, x2 in PARTS.values():
        box = (int(w * x1), int(h * y1), int(w * x2), int(h * y2))
        if box[2] - box[0] < 32 or box[3] - box[1] < 32:
            out.append(im.resize((side, side), Image.LANCZOS))
            continue
        c = im.crop(box)
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        out.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    return out


print("加载模型…")
clip_model = ChineseCLIPModel.from_pretrained(CLIP_NAME).eval()
clip_proc = ChineseCLIPProcessor.from_pretrained(CLIP_NAME)
dino = Dinov2Model.from_pretrained(DINO_NAME).eval()
dino_proc = AutoImageProcessor.from_pretrained(DINO_NAME)
import torch  # noqa: E402


def enc_clip(images):
    with torch.no_grad():
        inp = clip_proc(images=images, return_tensors="pt")
        v = clip_model.vision_model(pixel_values=inp["pixel_values"])
        f = clip_model.visual_projection(v.pooler_output)
        f = f / f.norm(p=2, dim=-1, keepdim=True)
    return f.numpy().astype("float32")


def enc_dino(images):
    with torch.no_grad():
        inp = dino_proc(images=images, return_tensors="pt")
        out = dino(**inp)
        f = out.pooler_output          # CLS token
        f = f / f.norm(p=2, dim=-1, keepdim=True)
    return f.numpy().astype("float32")


# ---------- 取样本 ----------
rows = json.load(open("shots/judged_21.json", encoding="utf-8"))
extra = server.rows(
    """SELECT pair_key, verdict, score FROM yingd.selection_calib_pairs
       WHERE owner_id=%s AND verdict IS NOT NULL AND score IS NOT NULL""", ("u_local",))
seen = {r["pk"] for r in rows}
for e in extra:
    if e["pair_key"] not in seen:
        rows.append({"pk": e["pair_key"], "v": e["verdict"], "s": float(e["score"])})

idx = server.load_index()
keys = idx["keys"]
pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}

pairs = []
for r in rows:
    left, right = r["pk"].split("|")
    t, k = left.split(":", 1)
    i, j = pos.get((t, str(k))), pos.get(("ods", str(right)))
    if i is None or j is None:
        continue
    pairs.append((r["v"], keys[i].get("img_url"), keys[j].get("img_url")))
print(f"样本 {len(pairs)} 对：同款 {sum(1 for p in pairs if p[0]=='same')} / "
      f"不同款 {sum(1 for p in pairs if p[0]!='same')}")

# ---------- 编码 ----------
print("编码中（CLIP 四区 + DINOv2 整图/四区）…")
data = []
for n, (v, ua, ub) in enumerate(pairs, 1):
    a, b = grab(ua), grab(ub)
    if a is None or b is None:
        continue
    a, b = prepare(a), prepare(b)
    ca, cb = crops(a, 224), crops(b, 224)
    va, vb = enc_clip(ca), enc_clip(cb)
    s_clip = float(np.mean([float(np.dot(va[x], vb[x])) for x in range(len(PARTS))]))

    da, db = crops(a, 256), crops(b, 256)
    dva, dvb = enc_dino(da), enc_dino(db)
    s_dino4 = float(np.mean([float(np.dot(dva[x], dvb[x])) for x in range(len(PARTS))]))
    s_dino4min = float(np.min([float(np.dot(dva[x], dvb[x])) for x in range(len(PARTS))]))

    fa = enc_dino([a.resize((256, 256), Image.LANCZOS)])[0]
    fb = enc_dino([b.resize((256, 256), Image.LANCZOS)])[0]
    s_dino1 = float(np.dot(fa, fb))

    data.append({"v": v, "clip": s_clip, "dino1": s_dino1,
                 "dino4": s_dino4, "dino4min": s_dino4min})
    if n % 5 == 0:
        print(f"  {n}/{len(pairs)}")

json.dump(data, open("calibration/model_compare.json", "w", encoding="utf-8"), indent=1)


def auc(p, n):
    allv = np.concatenate([p, n])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


P = [d for d in data if d["v"] == "same"]
N = [d for d in data if d["v"] != "same"]
print(f"\n{'方案':<26}{'同款min':>9}{'不同款max':>10}{'间隔':>9}{'AUC':>8}")
for name, k in (("A CLIP 四区（线上）", "clip"),
                ("B DINOv2 整图", "dino1"),
                ("C DINOv2 四区均值", "dino4"),
                ("D DINOv2 四区取最小", "dino4min")):
    p = np.array([d[k] for d in P])
    n = np.array([d[k] for d in N])
    print(f"{name:<26}{p.min():>9.4f}{n.max():>10.4f}{p.min()-n.max():>+9.4f}{auc(p, n):>8.4f}")

print(f"\n{'融合（CLIP: DINOv2四区）':<26}")
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    p = np.array([w * d["clip"] + (1 - w) * d["dino4"] for d in P])
    n = np.array([w * d["clip"] + (1 - w) * d["dino4"] for d in N])
    print(f"  {w:.1f} : {1-w:.1f}{'':<16}{p.min():>9.4f}{n.max():>10.4f}"
          f"{p.min()-n.max():>+9.4f}{auc(p, n):>8.4f}")

print(f"\n{'#':>3}{'判定':>5}{'CLIP':>8}{'DINO整图':>9}{'DINO四区':>9}{'DINO最小':>9}")
for i, d in enumerate(data, 1):
    print(f"{i:>3}{d['v']:>5}{d['clip']:>8.4f}{d['dino1']:>9.4f}{d['dino4']:>9.4f}{d['dino4min']:>9.4f}")

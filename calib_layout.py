# -*- coding: utf-8 -*-
"""编码方案对撞：拼图被非等比压扁，换成不压扁的布局能不能把边界带分开

问题
----
ChineseCLIPProcessor 的 do_center_crop=False、size=224×224，也就是**直接 resize 不裁切**。
当前三区横排拼图约 840×336，被硬拉到 224×224：
    横向压缩 3.75×、纵向压缩 1.5×
三区都还在，但每区实际只剩 ~74×224 的有效分辨率——**肩带宽窄这类横向细节被压没了**。
这正好解释了为什么「同结构不同款」在 0.92–0.96 区间切不开。

对撞三个方案（同一批图，同一模型，只改布局）
--------------------------------------------
    A 当前：三区横排 840×336 → 压扁到 224×224
    B 方形：三区各裁成正方形 336×336，2×2 拼成 672×672 → 等比缩到 224×224（每区 112×112 无失真）
    C 分区：三个区分别编码，向量平均后再归一化（每区都是完整 224×224，成本 3×）

评价
----
用线上真实边界带做样本，不依赖小标注集：
    正类（铁同款）  s1≥0.975 的 9 条
    负类（同结构不同款）s1∈[0.92,0.96) 且 margin 大的 45 条里抽 12 条
指标：负类最高分、正类最低分、间隔、AUC。
"""
from __future__ import annotations

import io
import json
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
import yaml
import pymysql
from PIL import Image, ImageDraw

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from transformers import ChineseCLIPModel, ChineseCLIPProcessor  # noqa: E402

MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
CACHE = Path("calibration/patch_cache")

PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
}


# ---------- 图片处理 ----------

def strip_caption(im: Image.Image) -> Image.Image:
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(src) -> Image.Image:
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
        im = im.crop((max(0, left - mx), max(0, top - my),
                      min(w, right + mx), min(h, bottom + my)))
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.LANCZOS)
    return im


def collage_strip(im: Image.Image, height: int = 336) -> Image.Image:
    """A 当前方案：三区横排（会被压扁）"""
    im = strip_caption(im)
    w, h = im.size
    pieces = []
    for y1, y2, x1, x2 in PARTS.values():
        c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        cw, ch = c.size
        pieces.append(c.resize((max(1, int(cw * height / ch)), height), Image.LANCZOS))
    total = sum(p.size[0] for p in pieces)
    canvas = Image.new("RGB", (total, height), (255, 255, 255))
    x = 0
    for p in pieces:
        canvas.paste(p, (x, 0))
        x += p.size[0]
    return canvas


def collage_square(im: Image.Image, side: int = 336) -> Image.Image:
    """B 方形方案：三区各取中心正方形，2×2 排列，最后一个格子填白（等比不压扁）"""
    im = strip_caption(im)
    w, h = im.size
    cells = []
    for y1, y2, x1, x2 in PARTS.values():
        c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        cells.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    canvas = Image.new("RGB", (side * 2, side * 2), (255, 255, 255))
    for k, c in enumerate(cells):
        canvas.paste(c, ((k % 2) * side, (k // 2) * side))
    return canvas


def crops3(im: Image.Image) -> list[Image.Image]:
    """C 分区方案的三个区（各自独立编码）"""
    im = strip_caption(im)
    w, h = im.size
    return [im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
            for y1, y2, x1, x2 in PARTS.values()]


# ---------- 取样本 ----------

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
my = cfg["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)


def q(sql, args=()):
    with conn.cursor() as c:
        c.execute(sql, args)
        return c.fetchall()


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


run = q("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")[0]["run_id"]
allrows = q("""SELECT market_img_url, own_best_img_url, own_best_score
               FROM yingd.selection_opportunities WHERE run_id=%s""", (run,))

pos_rows = [r for r in allrows if float(r["own_best_score"] or 0) >= 0.975]
mid_rows = [r for r in allrows if 0.92 <= float(r["own_best_score"] or 0) < 0.96]
random.seed(20261206)
neg_rows = random.sample(mid_rows, min(12, len(mid_rows)))
print(f"正类(≥0.975) {len(pos_rows)} 条   负类(0.92-0.96) 抽 {len(neg_rows)} 条")

pairs = [("同款", r) for r in pos_rows] + [("不同款", r) for r in neg_rows]


# ---------- 编码 ----------

print("加载模型…")
model = ChineseCLIPModel.from_pretrained(MODEL_NAME).eval()
proc = ChineseCLIPProcessor.from_pretrained(MODEL_NAME)


def encode(images: list[Image.Image]) -> np.ndarray:
    import torch
    with torch.no_grad():
        inputs = proc(images=images, return_tensors="pt")
        vision = model.vision_model(pixel_values=inputs["pixel_values"])
        feat = model.visual_projection(vision.pooler_output)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.numpy().astype("float32")


print("下载并预处理图片…")
prepared = []
for label, r in pairs:
    a = grab(r["market_img_url"])
    b = grab(r["own_best_img_url"])
    if a is None or b is None:
        continue
    prepared.append((label, prepare(a), prepare(b)))
print(f"可用对 {len(prepared)} / {len(pairs)}")

METHODS = {
    "A 当前·横排压扁": lambda im: encode([collage_strip(im)])[0],
    "B 方形 2×2": lambda im: encode([collage_square(im)])[0],
    "C 三区分别编码·平均": lambda im: (lambda v: (v / np.linalg.norm(v)))(encode(crops3(im)).mean(axis=0)),
}

results = {}
for name, fn in METHODS.items():
    va = [fn(p[1]) for p in prepared]
    vb = [fn(p[2]) for p in prepared]
    scores = np.array([float(np.dot(x, y)) for x, y in zip(va, vb)])
    lab = np.array([p[0] == "同款" for p in prepared])
    pos, neg = scores[lab], scores[~lab]
    auc = None
    if len(pos) and len(neg):
        allv = np.concatenate([pos, neg])
        order = np.argsort(allv)
        ranks = np.empty(len(allv))
        ranks[order] = np.arange(1, len(allv) + 1)
        auc = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    results[name] = {"scores": scores.tolist(), "labels": lab.tolist(), "auc": auc}
    print(f"\n===== {name} =====")
    print(f"  同款  n={len(pos)}  中位 {np.median(pos):.4f}  min {pos.min():.4f}")
    print(f"  不同款 n={len(neg)}  中位 {np.median(neg):.4f}  max {neg.max():.4f}")
    gap = np.median(pos) - np.median(neg)
    print(f"  中位间隔 {gap:+.4f}   AUC {auc:.4f}")
    thr_best, acc_best = 0, 0
    for thr in np.arange(0.90, 0.999, 0.002):
        acc = ((scores >= thr) == lab).mean()
        if acc > acc_best:
            acc_best, thr_best = acc, thr
    print(f"  最优单阈值 {thr_best:.3f}  准确率 {acc_best * 100:.1f}%")

json.dump(results, open("calibration/collage_layout_report.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n已存 calibration/collage_layout_report.json")

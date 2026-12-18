# -*- coding: utf-8 -*-
"""叠加判断实验：分区单独高分辨率编码 vs 现有 2×2 拼图

为什么做这个实验
----------------
用户看截图指出：俞兆林「V型波边·无痕光面」与古今那款相似分 96.0%，但明显不是一个款。
他要求「从产品的纹路和肩带宽度及其他维度做一轮叠加判断」。

现在的编码方式：四区各裁正方形 336×336 → 拼成 672×672 → CLIP 直接 resize 到 224×224。
**每格实际只剩 112×112**，纹理（蕾丝/光面/点胶）和肩带宽窄这些细节被降采样掉了。

CLIP 零样本读属性标签已验死（两轮 AUC 0.799 / 0.706，类别塌缩）。
但"分区比对"不需要语义标签——只要分别编码再比距离即可，这条路没试过。

方案
----
    A 现有：四区 2×2 拼图，1 次前向，每格等效 112×112
    B 分区：四区各自 224×224 完整编码，取均值（每区都是满分辨率）
    C 分区+否决：四区各自编码，取均值，但任一区低于阈值就判不同款
    D 五区+否决：四区基础上加「纹理区」（杯面中心高倍放大），逐区否决

样本
----
    正类：线上批次里 s1≥0.975 的（此前抽查看全是真同款）
    负类：s1∈[0.92,0.96) 的（此前抽 8 条看图 8/8 全是不同款）
    + 运营标注的 5 组（1 同款 4 不同款）
"""
from __future__ import annotations

import io
import json
import os
import random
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
CACHE.mkdir(parents=True, exist_ok=True)
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")

# 四区 + 纹理区。肩带区收窄到上半部，把「肩带的宽窄与材质」框进去；
# 罩杯区上移一点，让杯面纹理占更多画面；纹理区是杯面中心的再放大。
REGIONS = {
    "肩带": (0.05, 0.34, 0.16, 0.84),
    "罩杯": (0.30, 0.68, 0.16, 0.84),
    "下扒": (0.58, 0.80, 0.20, 0.80),
    "前中": (0.30, 0.62, 0.34, 0.66),
    "纹理": (0.34, 0.62, 0.24, 0.76),
}

# 上一轮拼图用的边界（线上索引 clip-b16-square4 就是这组），拿来对比
OLD_REGIONS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "前中": (0.26, 0.62, 0.32, 0.68),
}


def strip_caption(im: Image.Image) -> Image.Image:
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def prepare(src) -> Image.Image:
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


def collage(im: Image.Image, names, side=336) -> Image.Image:
    """把指定区域裁正方形后排成 2×2 或 3×2（数量决定网格）"""
    w, h = im.size
    cells = []
    for n in names:
        y1, y2, x1, x2 = REGIONS[n]
        c = im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))
        cw, ch = c.size
        s = min(cw, ch)
        ox, oy = (cw - s) // 2, (ch - s) // 2
        cells.append(c.crop((ox, oy, ox + s, oy + s)).resize((side, side), Image.LANCZOS))
    cols = 2
    rows = (len(cells) + 1) // 2
    canvas = Image.new("RGB", (side * cols, side * rows), (255, 255, 255))
    for k, c in enumerate(cells):
        canvas.paste(c, ((k % cols) * side, (k // cols) * side))
    return canvas


def region_crop(im: Image.Image, name, regs=None) -> Image.Image:
    regs = regs or REGIONS
    w, h = im.size
    y1, y2, x1, x2 = regs[name]
    return im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))


def per_region(names, regs=None):
    """返回 dict: 区域名 -> (vecs_a, vecs_b)"""
    out = {}
    for n in names:
        ca = encode([region_crop(d[1], n, regs) for d in data])
        cb = encode([region_crop(d[2], n, regs) for d in data])
        out[n] = (ca, cb)
        print(f"  编码完成 {n}")
    return out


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


# ---------- 取样本 ----------
import sys  # noqa: E402
sys.path.insert(0, ".")
import server  # noqa: E402
server._conn.set(server._new_conn())

run = server.scalar("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
rows = server.rows("""SELECT market_img_url a, own_best_img_url b, own_best_score s
                      FROM yingd.selection_opportunities WHERE run_id=%s""", (run,))
pos = [r for r in rows if float(r["s"] or 0) >= 0.975]
neg = [r for r in rows if 0.92 <= float(r["s"] or 0) < 0.96]
random.seed(20261206)
neg = random.sample(neg, min(12, len(neg)))
print(f"批次 {run}   正类 {len(pos)}   负类 {len(neg)}")

pairs = [("同款", r["a"], r["b"]) for r in pos] + [("不同款", r["a"], r["b"]) for r in neg]

# 叠加运营标注的 10 张图（5 组）
ANNO = [
    (CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
     CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg", "同款"),
    (CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
     CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg", "不同款"),
    (CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
     CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg", "不同款"),
    (CLIPDIR / "clipboard-2026-12-06T05-03-00-679Z-cdc6e74e.jpg",
     CLIPDIR / "clipboard-2026-12-06T05-03-00-680Z-0716f6c7.jpg", "不同款"),
    (CLIPDIR / "clipboard-2026-12-06T05-03-00-681Z-f540079b.jpg",
     CLIPDIR / "clipboard-2026-12-06T05-03-00-682Z-ba81558e.jpg", "不同款"),
]

print("加载模型…")
model = ChineseCLIPModel.from_pretrained(MODEL_NAME).eval()
proc = ChineseCLIPProcessor.from_pretrained(MODEL_NAME)


def encode(images):
    import torch
    with torch.no_grad():
        inputs = proc(images=images, return_tensors="pt")
        vision = model.vision_model(pixel_values=inputs["pixel_values"])
        feat = model.visual_projection(vision.pooler_output)
        feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.numpy().astype("float32")


print("下载 + 预处理…")
data = []
for label, ua, ub in pairs:
    a, b = grab(ua), grab(ub)
    if a is None or b is None:
        continue
    data.append((label, prepare(a), prepare(b), "线上"))
for pa, pb, label in ANNO:
    if not pa.exists() or not pb.exists():
        continue
    data.append((label, prepare(pa), prepare(pb), "标注"))
print(f"可用对 {len(data)}（线上 {sum(1 for d in data if d[3]=='线上')} / 标注 {sum(1 for d in data if d[3]=='标注')}）")


def auc_of(pos_v, neg_v):
    if not len(pos_v) or not len(neg_v):
        return float("nan")
    allv = np.concatenate([pos_v, neg_v])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return (ranks[:len(pos_v)].sum() - len(pos_v) * (len(pos_v) + 1) / 2) / (len(pos_v) * len(neg_v))


def report(name, scores, labels):
    p = scores[labels == 1]
    n = scores[labels == 0]
    print(f"\n===== {name} =====")
    print(f"  同款  n={len(p)}  中位 {np.median(p):.4f}  min {p.min():.4f}")
    print(f"  不同款 n={len(n)}  中位 {np.median(n):.4f}  max {n.max():.4f}")
    print(f"  间隔 {np.median(p) - np.median(n):+.4f}   AUC {auc_of(p, n):.4f}")
    best_t, best_acc = 0, 0
    for t in np.arange(0.82, 0.995, 0.002):
        acc = ((scores >= t) == labels).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    print(f"  最优单阈值 {best_t:.3f}  准确率 {best_acc * 100:.1f}%")


labels = np.array([d[0] == "同款" for d in data])
results = {}

# ---------- A 现有拼图 ----------
four = ["肩带", "罩杯", "下扒", "前中"]
va = encode([collage(d[1], four) for d in data])
vb = encode([collage(d[2], four) for d in data])
sa = np.array([float(np.dot(x, y)) for x, y in zip(va, vb)])
results["A 四区拼图"] = sa
report("A 现有四区 2×2 拼图（每格等效 112×112）", sa, labels)

# ---------- B 分区单独编码 均值 ----------
names4 = ["肩带", "罩杯", "下扒", "前中"]
print("\nB 分区单独编码（每区满分辨率 224×224，NEW 收窄边界）…")
rs = per_region(names4)
sc = {n: np.array([float(np.dot(x, y)) for x, y in zip(rs[n][0], rs[n][1])]) for n in names4}
print("  各区单独表现：")
for n in names4:
    p, q = sc[n][labels == 1], sc[n][labels == 0]
    print(f"    {n}  同款中位 {np.median(p):.4f}  不同款中位 {np.median(q):.4f}  "
          f"间隔 {np.median(p) - np.median(q):+.4f}  AUC {auc_of(p, q):.4f}")

mean4 = np.mean([sc[n] for n in names4], axis=0)
results["B 分区均值"] = mean4
report("B 四区分别编码取均值（NEW 收窄边界）", mean4, labels)

# ---------- B0 用上一轮验证过的旧边界 ----------
print("\nB0 四区分别为满分辨率，但用上一轮的旧边界…")
r0 = per_region(names4, OLD_REGIONS)
sc0 = {n: np.array([float(np.dot(x, y)) for x, y in zip(r0[n][0], r0[n][1])]) for n in names4}
print("  各区单独表现（旧边界）：")
for n in names4:
    p, q = sc0[n][labels == 1], sc0[n][labels == 0]
    print(f"    {n}  同款中位 {np.median(p):.4f}  不同款中位 {np.median(q):.4f}  "
          f"间隔 {np.median(p) - np.median(q):+.4f}  AUC {auc_of(p, q):.4f}")
mean0 = np.mean([sc0[n] for n in names4], axis=0)
results["B0 旧边界分区均值"] = mean0
report("B0 四区分别编码取均值（OLD 上一轮边界）", mean0, labels)

# 新旧边界混合：肩带用新边界（更聚焦），其余用旧边界
mix = np.mean([sc["肩带"], sc0["罩杯"], sc0["下扒"], sc0["前中"]], axis=0)
results["Bo 肩带新其余旧"] = mix
report("Bo 肩带区用新边界、其余用旧边界", mix, labels)

# 逐区挑最好的边界：肩带/罩杯/下扒用旧（AUC 高），前中用新
best = np.mean([sc0["肩带"], sc0["罩杯"], sc0["下扒"], sc["前中"]], axis=0)
results["Bp 逐区最优边界"] = best
report("Bp 逐区挑最优边界（肩带/罩杯/下扒用旧，前中用新）", best, labels)

# ---------- C 分区均值 + 任一区否决 ----------
min4 = np.min([sc[n] for n in names4], axis=0)
results["C 分区最小分"] = min4
report("C 四区分别编码取最小分（等同硬否决）", min4, labels)

# ---------- D 五区（加纹理）+ 均值 / 最小 ----------
print("\nD 加纹理区（杯面中心高倍放大）…")
names5 = names4 + ["纹理"]
r5 = per_region(["纹理"])
sc["纹理"] = np.array([float(np.dot(x, y)) for x, y in zip(r5["纹理"][0], r5["纹理"][1])])
p, q = sc["纹理"][labels == 1], sc["纹理"][labels == 0]
print(f"    纹理  同款中位 {np.median(p):.4f}  不同款中位 {np.median(q):.4f}  "
      f"间隔 {np.median(p) - np.median(q):+.4f}  AUC {auc_of(p, q):.4f}")

mean5 = np.mean([sc[n] for n in names5], axis=0)
results["D 五区均值"] = mean5
report("D 五区（含纹理）均值", mean5, labels)

# ---------- E 加权：肩带与罩杯权重更高 ----------
W = {"肩带": 0.30, "罩杯": 0.30, "下扒": 0.15, "前中": 0.10, "纹理": 0.15}
weighted = np.sum([sc[n] * W[n] for n in names5], axis=0)
results["E 五区加权"] = weighted
report("E 五区加权（肩带 0.30 / 罩杯 0.30 / 纹理 0.15 / 下扒 0.15 / 前中 0.10）",
       weighted, labels)

# ---------- 明细 ----------
print("\n=== 逐对明细（看难负例被压到多少）===")
print(f"{'真实':<6}{'A拼图':>8}{'B均值':>8}{'C最小':>8}{'D五区':>8}{'E加权':>8}")
for i, d in enumerate(data):
    print(f"{d[0]:<6}{sa[i]:>8.4f}{mean4[i]:>8.4f}{min4[i]:>8.4f}{mean5[i]:>8.4f}{weighted[i]:>8.4f}"
          f"   {d[3]}")

json.dump({k: v.tolist() for k, v in results.items()} |
          {"labels": labels.tolist(), "meta": [d[3] for d in data]},
          open("calibration/overlay_report.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\n已存 calibration/overlay_report.json")

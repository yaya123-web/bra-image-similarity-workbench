# -*- coding: utf-8 -*-
"""从图片直接识别文胸结构属性（零样本），再按属性判断款式相似度。

为什么走这条路：
    整图余弦比的是「拍摄风格」，跨店铺时模特/背景差异大于产品差异，物理上限就在 0.90。
    但「肩带是细还是宽」「杯型是三角还是全罩」这类属性，是**视觉上可辨的局部结构**，
    正是 CLIP 文本-图像对齐最擅长的用法（zero-shot attribute classification）。
    而且它完全不依赖标题。

做法：
    每个维度给若干候选中文描述 → 文本端编码 → 与该图图像端算相似度 → 取最高分作为该维标签，
    同时记录 top1-top2 差当作置信度。两图逐维比对，得到结构一致度。

验证集：运营标注的 3 组 + 索引里的跨店同款/不同款各 12 对。
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")
CACHE = Path("calibration/patch_cache")
CACHE.mkdir(parents=True, exist_ok=True)

USER6 = [
    CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",
]
USER_NAMES = ["图1 猫人2件装小胸聚拢", "图2 猫人2件装轻薄透气", "图3 猫人灰色三角杯",
              "图4 都市丽人V型波浪边", "图5 粉底液光面平铺", "图6 猫人针织点胶平铺"]
USER_LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}

# ---- 结构维度候选（写成像图像描述，中文 CLIP 效果比关键词好）----
DIMS = {
    "肩带": [
        ("细肩带", "一件肩带很细的内衣"),
        ("宽肩带", "一件肩带很宽的内衣"),
        ("无肩带", "一件没有肩带的抹胸式内衣"),
        ("交叉肩带", "一件肩带在背后交叉的内衣"),
        ("背心式", "一件背心式内衣，肩带和衣身连成一片"),
    ],
    "杯型": [
        ("三角杯", "一件三角杯内衣，罩杯呈三角形"),
        ("半杯", "一件半杯内衣，只包住胸部下半部分"),
        ("四分之三杯", "一件四分之三杯内衣"),
        ("全罩杯", "一件全罩杯内衣，把胸部完全包住"),
        ("一片式模杯", "一件一片式模压成型的光面内衣"),
    ],
    "杯口形状": [
        ("深V杯口", "一件杯口是深V型的内衣"),
        ("圆润杯口", "一件杯口是圆润弧线的内衣"),
        ("波浪花边杯口", "一件杯口带波浪花边的内衣"),
        ("平直杯口", "一件杯口是一字平直的内衣"),
    ],
    "承托": [
        ("有钢圈", "一件带钢圈的内衣"),
        ("软支撑", "一件软支撑无钢圈的内衣"),
        ("无钢圈无支撑", "一件没有任何承托结构的薄款内衣"),
    ],
    "面料": [
        ("蕾丝", "一件满是蕾丝花纹的内衣"),
        ("光面无痕", "一件光面无痕的光滑面料内衣"),
        ("针织罗纹", "一件针织罗纹纹理的内衣"),
        ("网纱", "一件半透明网纱面料的内衣"),
    ],
    "背型": [
        ("后扣", "一件后背有排扣的内衣"),
        ("前扣", "一件扣子在正前方的内衣"),
        ("无扣套头", "一件没有搭扣的背心式内衣"),
    ],
}

# 判定权重：杯型和肩带最重要，面料最不重要（最容易做差异化）
WEIGHTS = {"杯型": 0.30, "肩带": 0.25, "杯口形状": 0.18, "承托": 0.12, "面料": 0.08, "背型": 0.07}


def strip_caption(im: Image.Image) -> Image.Image:
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def bigrams(s):
    t = re.sub(r"[\s\W_]+", "", str(s or ""))
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else set()


def dice(a, b):
    A, B = bigrams(a), bigrams(b)
    return 0.0 if not A or not B else 2 * len(A & B) / (len(A) + len(B))


def grab(url: str):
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
        im.save(p, quality=92)
        return im
    except Exception:
        return None


def main():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    # ---------- 文本端：把每个候选描述编码一次 ----------
    flat, index = [], []
    for dim, cands in DIMS.items():
        for label, text in cands:
            flat.append(text)
            index.append((dim, label))
    with torch.no_grad():
        tin = proc(text=flat, return_tensors="pt", padding=True)
        tout = model.text_model(**tin)
        tf = model.text_projection(tout.last_hidden_state[:, 0, :])
        tf = tf / tf.norm(p=2, dim=-1, keepdim=True)
    T = tf.cpu().numpy()
    print(f"文本候选 {len(flat)} 条，维度 {T.shape[1]}")

    # 每个维度的候选在 T 里的下标区间
    spans, at = {}, 0
    for dim, cands in DIMS.items():
        spans[dim] = (at, at + len(cands))
        at += len(cands)

    def img_feat(im: Image.Image):
        with torch.no_grad():
            inp = proc(images=[strip_caption(im)], return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            f = model.visual_projection(vis.pooler_output)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.cpu().numpy()[0]

    def attrs(v: np.ndarray):
        """每个维度取 argmax，返回 {dim: (label, score, margin)}"""
        out = {}
        for dim, (a, b) in spans.items():
            sc = T[a:b] @ v
            order = np.argsort(-sc)
            lab = DIMS[dim][order[0]][0]
            out[dim] = (lab, float(sc[order[0]]), float(sc[order[0]] - sc[order[1]]))
        return out

    def structural_sim(A: dict, B: dict):
        """按维度一致度加权，返回 0~1 与逐维明细。"""
        total, detail = 0.0, []
        for dim, w in WEIGHTS.items():
            same = A[dim][0] == B[dim][0]
            total += w * (1.0 if same else 0.0)
            detail.append((dim, A[dim][0], B[dim][0], same))
        return total, detail

    # ---------- 组织样本 ----------
    pairs = []
    imgs6 = [Image.open(f).convert("RGB") for f in USER6]
    feats6 = [img_feat(im) for im in imgs6]
    attrs6 = [attrs(v) for v in feats6]

    print("\n===== 6 张图的属性识别结果 =====")
    for n, (name, at_) in enumerate(zip(USER_NAMES, attrs6), 1):
        print(f"\n  图{n} {name}")
        for dim in DIMS:
            lab, sc, mg = at_[dim]
            print(f"     {dim:6s} {lab:10s} 相似度 {sc:.4f}  领先优势 {mg:+.4f}")

    for (i, j), lab in USER_LABELS.items():
        pairs.append((feats6[i], feats6[j], attrs6[i], attrs6[j], lab,
                      f"运营标注 图{i+1}-图{j+1}"))

    # 索引里的跨店样本
    sys.path.insert(0, '.')
    import server
    server._conn.set(server._new_conn())
    idx = server.load_index()
    keys, vecs = idx["keys"], idx["vectors"]
    own = [k for k, kk in enumerate(keys) if kk.get("source_type") == "ods"]
    mkt = [k for k, kk in enumerate(keys) if kk.get("source_type") in ("comp", "rank", "search")]
    S = vecs[mkt] @ vecs[own].T
    ownt = [keys[k].get("item_name") or "" for k in own]

    pos_pool, neg_pool = [], []
    for n, k in enumerate(mkt):
        t = keys[k].get("item_name") or ""
        if not t:
            continue
        c = int(np.argmax(S[n]))
        d = dice(t, ownt[c])
        rec = (k, own[c], float(S[n, c]), d)
        if d >= 0.85:
            pos_pool.append(rec)
        elif d < 0.30:
            neg_pool.append(rec)
    pos_pool.sort(key=lambda x: -x[3])
    for mi, oi, sc, d in pos_pool[:12]:
        a = grab(keys[mi]["img_url"]); b = grab(keys[oi]["img_url"])
        if a and b:
            fa, fb = img_feat(a), img_feat(b)
            pairs.append((fa, fb, attrs(fa), attrs(fb), 1, f"跨店同款 标题{d:.2f} 图分{sc:.3f}"))
    for mi, oi, sc, d in neg_pool[:12]:
        a = grab(keys[mi]["img_url"]); b = grab(keys[oi]["img_url"])
        if a and b:
            fa, fb = img_feat(a), img_feat(b)
            pairs.append((fa, fb, attrs(fa), attrs(fb), 0, f"跨店不同款 标题{d:.2f} 图分{sc:.3f}"))

    # ---------- 报告 ----------
    rows = []
    for fa, fb, A, B, lab, tag in pairs:
        ssim, detail = structural_sim(A, B)
        imgcos = float(fa @ fb)
        rows.append((tag, lab, imgcos, ssim, detail))

    print(f"\n\n{'样本':32s} {'真实':6s} {'图余弦':>8s} {'结构一致':>9s}  不一致的维度")
    print("-" * 104)
    for tag, lab, ic, ss, detail in rows:
        bad = "、".join(f"{d}({a}/{b})" for d, a, b, same in detail if not same)
        print(f"{tag[:32]:32s} {'同款' if lab else '不同款':6s} {ic:8.4f} {ss:9.3f}  {bad[:46]}")

    def auc(vals, labs):
        pos = [v for v, l in zip(vals, labs) if l == 1]
        neg = [v for v, l in zip(vals, labs) if l == 0]
        if not pos or not neg:
            return 0.5
        c = sum(1 for p in pos for q in neg if p > q) + 0.5 * sum(1 for p in pos for q in neg if p == q)
        return c / (len(pos) * len(neg))

    labs = [r[1] for r in rows]
    print("\n===== 判别力 =====")
    print(f"   图余弦       AUC {auc([r[2] for r in rows], labs):.3f}")
    print(f"   结构一致度   AUC {auc([r[3] for r in rows], labs):.3f}")
    for name, k in (("图余弦", 2), ("结构一致度", 3)):
        p = [r[k] for r in rows if r[1] == 1]
        n = [r[k] for r in rows if r[1] == 0]
        if p and n:
            print(f"   {name:10s} 同款中位 {np.median(p):.3f}  不同款中位 {np.median(n):.3f}  "
                  f"间隔 {np.median(p)-np.median(n):+.3f}")

    print("\n===== 只看运营标注的 3 组 =====")
    for tag, lab, ic, ss, detail in rows:
        if tag.startswith("运营标注"):
            print(f"   {tag:18s} 真实{'同款' if lab else '不同款'}  图余弦 {ic:.4f}  结构一致 {ss:.3f}")

    json.dump([{"tag": t, "label": l, "img_cos": c, "struct": s,
                "diff": [d for d, a, b, same in det if not same]}
               for t, l, c, s, det in rows],
              open("calibration/attrs_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存 calibration/attrs_report.json")


if __name__ == "__main__":
    main()

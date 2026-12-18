# -*- coding: utf-8 -*-
"""决胜实验：patch 级局部匹配 vs 整图池化。

为什么整图池化不行：
    池化把 196 个 patch 压成 1 个向量，模特脸/手臂/背景/文案全被平均进去。
    跨店铺时这些东西差异极大，把「产品本体」的同款信号淹掉了。

patch 级匹配的思路：
    两图各自 196 个 patch 向量，做 196×196 相似度矩阵，
    对每个 patch 找对面最像的，取 top-k 均值（双向平均）。
    同款 → 产品区域的 patch 能跨模特/跨背景对上
    不同款 → 找不到对应 patch

数据集：
    A. 运营标注的 3 组 6 图（同款1 / 不同款2）
    B. 索引里「标题≥0.85」的同款对（跨店铺真同款，最难的场景）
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
from PIL import Image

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
USER_LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}


def bigrams(s):
    t = re.sub(r"[\s\W_]+", "", str(s or ""))
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else set()


def dice(a, b):
    A, B = bigrams(a), bigrams(b)
    return 0.0 if not A or not B else 2 * len(A & B) / (len(A) + len(B))


def grab(url: str) -> Image.Image | None:
    key = re.sub(r"[^A-Za-z0-9]+", "_", url)[-90:]
    p = CACHE / (key + ".jpg")
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://item.taobao.com/"})
        data = urllib.request.urlopen(req, timeout=25).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.save(p, quality=92)
        return im
    except Exception:
        return None


def strip_caption(im: Image.Image) -> Image.Image:
    im = im.copy()
    w, h = im.size
    from PIL import ImageDraw
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def main():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    # ---------- 组织样本 ----------
    pairs = []  # (imgA, imgB, label, tag)

    imgs6 = [Image.open(f).convert("RGB") for f in USER6]
    for (i, j), lab in USER_LABELS.items():
        pairs.append((imgs6[i], imgs6[j], lab, f"运营标注 图{i+1}-图{j+1}"))

    # 从索引挑跨店铺对
    sys.path.insert(0, '.')
    import server
    server._conn.set(server._new_conn())
    idx = server.load_index()
    keys, vecs = idx["keys"], idx["vectors"]
    own = [i for i, k in enumerate(keys) if k.get("source_type") == "ods"]
    mkt = [i for i, k in enumerate(keys) if k.get("source_type") in ("comp", "rank", "search")]
    S = vecs[mkt] @ vecs[own].T
    ownt = [keys[i].get("item_name") or "" for i in own]

    pos_pool, neg_pool = [], []
    for n, t in enumerate(keys[mkt[0]]["item_name"] and [keys[i].get("item_name") or "" for i in mkt]):
        if not t:
            continue
        c = int(np.argmax(S[n]))
        d = dice(t, ownt[c])
        rec = (mkt[n], own[c], float(S[n, c]), d)
        if d >= 0.85:
            pos_pool.append(rec)
        elif d < 0.30:
            neg_pool.append(rec)
    pos_pool.sort(key=lambda x: -x[3])
    neg_pool.sort(key=lambda x: x[0])

    for mi, oi, sc, d in pos_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((a, b, 1, f"跨店同款 标题{d:.2f} 图分{sc:.3f}"))
    for mi, oi, sc, d in neg_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((a, b, 0, f"跨店不同款 标题{d:.2f} 图分{sc:.3f}"))

    pos_pool_n = sum(1 for p in pairs if p[2] == 1)
    print(f"\n样本：{len(pairs)} 对（同款 {pos_pool_n}，不同款 {len(pairs)-pos_pool_n}）")

    # ---------- 两种打分 ----------
    def score_pool(im1, im2):
        with torch.no_grad():
            inp = proc(images=[strip_caption(im1), strip_caption(im2)], return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            f = model.visual_projection(vis.pooler_output)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return float(f[0] @ f[1])

    def score_patch(im1, im2, topk=8):
        with torch.no_grad():
            inp = proc(images=[strip_caption(im1), strip_caption(im2)], return_tensors="pt")
            out = model.vision_model(pixel_values=inp["pixel_values"])
            hid = out.last_hidden_state[:, 1:, :]          # 去掉 CLS，(2, 196, D)
            f = model.visual_projection(hid)                # 投到共享空间
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        A, B = f[0], f[1]
        M = A @ B.T                                         # 196 x 196
        k = min(topk, M.shape[0])
        ab = M.max(dim=1).values.topk(k).values.mean()
        ba = M.max(dim=0).values.topk(k).values.mean()
        return float((ab + ba) / 2)

    rows = []
    for a, b, lab, tag in pairs:
        rows.append((tag, lab, score_pool(a, b), score_patch(a, b)))

    # ---------- 报告 ----------
    print(f"\n{'样本':34s} {'真实':6s} {'整图池化':>9s} {'patch匹配':>10s}")
    print("-" * 66)
    for tag, lab, sp, sq in rows:
        print(f"{tag[:34]:34s} {'同款' if lab else '不同款':6s} {sp:9.4f} {sq:10.4f}")

    def auc(scores, labels):
        pos = [s for (t, l, s) in scores if l == 1]
        neg = [s for (t, l, s) in scores if l == 0]
        if not pos or not neg:
            return 0.5
        c = sum(1 for p in pos for q in neg if p > q) + 0.5 * sum(1 for p in pos for q in neg if p == q)
        return c / (len(pos) * len(neg))

    pool = [(t, l, p) for t, l, p, q in rows]
    patch = [(t, l, q) for t, l, p, q in rows]

    print("\n===== 判别力 =====")
    print(f"   整图池化   AUC {auc(pool, [r[1] for r in rows]):.3f}")
    print(f"   patch 匹配 AUC {auc(patch, [r[1] for r in rows]):.3f}")

    for name, sel in (("整图池化", 2), ("patch 匹配", 3)):
        pos = [r[sel] for r in rows if r[1] == 1]
        neg = [r[sel] for r in rows if r[1] == 0]
        if pos and neg:
            print(f"   {name:10s} 同款中位 {np.median(pos):.4f}  不同款中位 {np.median(neg):.4f}  "
                  f"中位间隔 {np.median(pos)-np.median(neg):+.4f}")

    # 只有运营标注那 3 组
    u = [r for r in rows if r[0].startswith("运营标注")]
    if u:
        print("\n===== 只看运营标注的 3 组 =====")
        for tag, lab, sp, sq in u:
            print(f"   {tag:20s} 真实{'同款' if lab else '不同款'}  池化 {sp:.4f}  patch {sq:.4f}")


if __name__ == "__main__":
    main()

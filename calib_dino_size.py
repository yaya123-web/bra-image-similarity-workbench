# -*- coding: utf-8 -*-
"""DINOv2-base vs DINOv2-large：整图方案，21 对金标准

base 已经 AUC 0.926（CLIP 0.787）。large 参数量 304M vs 86M，
但 CPU 上前向慢 3 倍左右。先看值不值，再决定重建用哪个。
"""
from __future__ import annotations

import json
import numpy as np
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from transformers import AutoImageProcessor, Dinov2Model  # noqa: E402
import torch  # noqa: E402

import sys
sys.path.insert(0, ".")
import calib_dinov2 as cd  # noqa: E402  复用它的取图/预处理


def encode_all(model, proc, images):
    with torch.no_grad():
        inp = proc(images=images, return_tensors="pt")
        out = model(**inp)
        f = out.pooler_output
        f = f / f.norm(p=2, dim=-1, keepdim=True)
    return f.numpy().astype("float32")


rows = json.load(open("shots/judged_21.json", encoding="utf-8"))
idx = cd.server.load_index()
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

imgs_a, imgs_b, labels = [], [], []
for v, ua, ub in pairs:
    a, b = cd.grab(ua), cd.grab(ub)
    if a is None or b is None:
        continue
    imgs_a.append(cd.prepare(a).resize((256, 256), cd.Image.LANCZOS))
    imgs_b.append(cd.prepare(b).resize((256, 256), cd.Image.LANCZOS))
    labels.append(v)


def auc(p, n):
    allv = np.concatenate([p, n])
    order = np.argsort(allv)
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    return (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


for name in ("facebook/dinov2-base", "facebook/dinov2-large"):
    print(f"\n=== {name} ===")
    proc = AutoImageProcessor.from_pretrained(name)
    model = Dinov2Model.from_pretrained(name).eval()
    print("  编码中…")
    fa = encode_all(model, proc, imgs_a)
    fb = encode_all(model, proc, imgs_b)
    s = np.array([float(np.dot(x, y)) for x, y in zip(fa, fb)])
    lab = np.array([x == "same" for x in labels])
    p, n = s[lab], s[~lab]
    print(f"  同款 min {p.min():.4f} 中位 {np.median(p):.4f}")
    print(f"  不同款 max {n.max():.4f} 中位 {np.median(n):.4f}")
    print(f"  间隔 {p.min()-n.max():+.4f}   AUC {auc(p, n):.4f}")
    # 每个样本的分数，便于逐条对比
    for i, (l, v) in enumerate(zip(labels, s), 1):
        print(f"    {i:>2} {l:<5}{v:.4f}")
    del model

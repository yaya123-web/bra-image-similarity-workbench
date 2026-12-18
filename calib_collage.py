# -*- coding: utf-8 -*-
"""落地前的成本验证：三区「分别编码再平均」能不能用「拼成一张图一次编码」等效替代。

分别编码：每张图 3 次 forward → 索引重建时间 ×3（约 2 小时）
拼图编码：每张图 1 次 forward → 只 ×1（约 45 分钟）

如果拼图 AUC 接近分别编码，就用拼图，落地成本减半。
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

USER6 = [
    CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
    CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",
]
USER_LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}

PARTS = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
}


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def crop(im, spec):
    y1, y2, x1, x2 = spec
    w, h = im.size
    return im.crop((int(w * x1), int(h * y1), int(w * x2), int(h * y2)))


def collage(im, size=336):
    """三区横排拼图，统一高度。"""
    crops = [crop(im, PARTS[k]) for k in PARTS]
    hh = size
    parts = []
    for c in crops:
        w, h = c.size
        parts.append(c.resize((int(w * hh / h), hh), Image.LANCZOS))
    total = sum(p.size[0] for p in parts)
    canvas = Image.new("RGB", (total, hh), (255, 255, 255))
    x = 0
    for p in parts:
        canvas.paste(p, (x, 0))
        x += p.size[0]
    return canvas


def bigrams(s):
    t = re.sub(r"[\s\W_]+", "", str(s or ""))
    return {t[i:i + 2] for i in range(len(t) - 1)} if len(t) >= 2 else set()


def dice(a, b):
    A, B = bigrams(a), bigrams(b)
    return 0.0 if not A or not B else 2 * len(A & B) / (len(A) + len(B))


def grab(url):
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

    def encode(imgs):
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), 8):
                chunk = imgs[i:i + 8]
                inp = proc(images=chunk, return_tensors="pt")
                vis = model.vision_model(pixel_values=inp["pixel_values"])
                f = model.visual_projection(vis.pooler_output)
                f = f / f.norm(p=2, dim=-1, keepdim=True)
                out.append(f.cpu().numpy())
        return np.vstack(out)

    def feats(im):
        base = strip_caption(im)
        names = list(PARTS)
        sep = encode([crop(base, PARTS[n]) for n in names])       # 3 次 forward
        col = encode([collage(base)])[0]                          # 1 次 forward
        full = encode([base])[0]                                  # 1 次 forward
        return {"sep": {n: sep[i] for i, n in enumerate(names)}, "col": col, "full": full}

    pairs = []
    imgs6 = [Image.open(f).convert("RGB") for f in USER6]
    F6 = [feats(i) for i in imgs6]
    for (i, j), lab in USER_LABELS.items():
        pairs.append((F6[i], F6[j], lab, f"运营标注 图{i+1}-图{j+1}"))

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
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((feats(a), feats(b), 1, f"跨店同款 标题{d:.2f}"))
    for mi, oi, sc, d in neg_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((feats(a), feats(b), 0, f"跨店不同款 标题{d:.2f}"))

    def auc(vals, labs):
        pos = [v for v, l in zip(vals, labs) if l == 1]
        neg = [v for v, l in zip(vals, labs) if l == 0]
        if not pos or not neg:
            return 0.5
        c = sum(1 for p in pos for q in neg if p > q) + 0.5 * sum(1 for p in pos for q in neg if p == q)
        return c / (len(pos) * len(neg))

    results = {"full": [], "sep": [], "col": []}
    labs = []
    detail = []
    W = {"肩带": 0.34, "罩杯": 0.33, "下扒": 0.33}
    for A, B, lab, tag in pairs:
        full = float(A["full"] @ B["full"])
        sep = sum(W[n] * float(A["sep"][n] @ B["sep"][n]) for n in PARTS)
        col = float(A["col"] @ B["col"])
        results["full"].append(full)
        results["sep"].append(sep)
        results["col"].append(col)
        labs.append(lab)
        detail.append((tag, lab, full, sep, col))

    print(f"\n样本 {len(pairs)} 对")
    print(f"\n{'方式':26s} {'AUC':>6s} {'同款中位':>9s} {'不同款中位':>10s} {'间隔':>8s} {'编码次数':>8s}")
    print("-" * 74)
    for key, name, n in (("full", "整图", 1), ("sep", "三区分别编码+加权", 3), ("col", "三区拼图一次编码", 1)):
        v = results[key]
        p = [x for x, l in zip(v, labs) if l == 1]
        q = [x for x, l in zip(v, labs) if l == 0]
        print(f"{name:26s} {auc(v, labs):6.3f} {np.median(p):9.4f} {np.median(q):10.4f} "
              f"{np.median(p)-np.median(q):+8.4f} {n:8d}")

    print(f"\n{'样本':30s} {'真实':4s} {'整图':>7s} {'分区':>7s} {'拼图':>7s}")
    print("-" * 62)
    for tag, lab, f, s, c in detail:
        print(f"{tag[:30]:30s} {'同' if lab else '不':4s} {f:7.4f} {s:7.4f} {c:7.4f}")

    json.dump({"detail": [{"tag": t, "label": l, "full": f, "sep": s, "col": c}
                          for t, l, f, s, c in detail]},
              open("calibration/collage_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存 calibration/collage_report.json")


if __name__ == "__main__":
    main()

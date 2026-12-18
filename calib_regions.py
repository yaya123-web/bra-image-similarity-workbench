# -*- coding: utf-8 -*-
"""第五次尝试，也是最贴合「按肩带和杯型判断」的一次：分区比。

前面失败的是「任意窗口取最大」——max 操作饱和，所有对都接近 0.999。
这次反过来：**固定对应区域对固定对应区域**，不做 max，直接比，避免饱和。

    肩带区  top 12%~42% × 中间 70%    → 只能看到肩带/锁骨，看不到罩杯
    罩杯区  中间 30%~75% × 中间 76%   → 只能看到罩杯轮廓和杯口
    下扒区  底部 55%~80% × 中间 70%   → 下扒宽度/钢圈位置

如果肩带区能单独把「细肩带 vs 宽肩带」分开，那这条路就成立。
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
USER_NAMES = ["图1 猫人2件装", "图2 猫人2件装", "图3 猫人灰三角",
              "图4 都市丽人波浪", "图5 粉底液平铺", "图6 猫人针织平铺"]
USER_LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}

# (y1%, y2%, x1%, x2%)
REGIONS = {
    "全图": (0.0, 1.0, 0.0, 1.0),
    "肩带区": (0.10, 0.44, 0.15, 0.85),
    "罩杯区": (0.28, 0.76, 0.12, 0.88),
    "下扒区": (0.55, 0.84, 0.15, 0.85),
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

    def vecs_of(im):
        """一张图 → {区域名: 向量}"""
        base = strip_caption(im)
        names = list(REGIONS)
        vs = encode([crop(base, REGIONS[n]) for n in names])
        return {n: vs[i] for i, n in enumerate(names)}

    # 样本
    pairs = []
    imgs6 = [Image.open(f).convert("RGB") for f in USER6]
    V6 = [vecs_of(i) for i in imgs6]
    for (i, j), lab in USER_LABELS.items():
        pairs.append((V6[i], V6[j], lab, f"运营标注 图{i+1}-图{j+1}"))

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
        (pos_pool if d >= 0.85 else neg_pool if d < 0.30 else []).append(rec) if d >= 0.85 or d < 0.30 else None
    pos_pool.sort(key=lambda x: -x[3])
    neg_pool.sort(key=lambda x: x[0])
    for mi, oi, sc, d in pos_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((vecs_of(a), vecs_of(b), 1, f"跨店同款 标题{d:.2f}"))
    for mi, oi, sc, d in neg_pool[:12]:
        a, b = grab(keys[mi]["img_url"]), grab(keys[oi]["img_url"])
        if a and b:
            pairs.append((vecs_of(a), vecs_of(b), 0, f"跨店不同款 标题{d:.2f}"))

    print(f"\n样本 {len(pairs)} 对，区域 {list(REGIONS)}")

    rows = []
    for A, B, lab, tag in pairs:
        rec = {"tag": tag, "label": lab}
        for r in REGIONS:
            rec[r] = float(A[r] @ B[r])
        rows.append(rec)

    def auc(vals, labs):
        pos = [v for v, l in zip(vals, labs) if l == 1]
        neg = [v for v, l in zip(vals, labs) if l == 0]
        if not pos or not neg:
            return 0.5
        c = sum(1 for p in pos for q in neg if p > q) + 0.5 * sum(1 for p in pos for q in neg if p == q)
        return c / (len(pos) * len(neg))

    labs = [r["label"] for r in rows]
    print(f"\n{'区域':8s} {'AUC':>6s} {'同款中位':>9s} {'不同款中位':>10s} {'间隔':>8s}")
    print("-" * 48)
    for r in REGIONS:
        vals = [x[r] for x in rows]
        p = [v for v, l in zip(vals, labs) if l == 1]
        n = [v for v, l in zip(vals, labs) if l == 0]
        print(f"{r:8s} {auc(vals, labs):6.3f} {np.median(p):9.4f} {np.median(n):10.4f} "
              f"{np.median(p)-np.median(n):+8.4f}")

    print("\n===== 分区加权组合 =====")
    combos = {
        "全图+肩带": {"全图": 0.5, "肩带区": 0.5},
        "肩带+罩杯": {"肩带区": 0.5, "罩杯区": 0.5},
        "肩带+罩杯+下扒": {"肩带区": 0.34, "罩杯区": 0.33, "下扒区": 0.33},
        "全图+肩带+罩杯": {"全图": 0.34, "肩带区": 0.33, "罩杯区": 0.33},
    }
    for name, w in combos.items():
        vals = [sum(w[k] * x[k] for k in w) for x in rows]
        p = [v for v, l in zip(vals, labs) if l == 1]
        n = [v for v, l in zip(vals, labs) if l == 0]
        print(f"   {name:16s} AUC {auc(vals, labs):.3f}  间隔 {np.median(p)-np.median(n):+.4f}")

    print(f"\n{'样本':30s} {'真实':5s} {'全图':>7s} {'肩带区':>7s} {'罩杯区':>7s} {'下扒区':>7s}")
    print("-" * 74)
    for x in rows:
        print(f"{x['tag'][:30]:30s} {'同' if x['label'] else '不':5s} "
              f"{x['全图']:7.4f} {x['肩带区']:7.4f} {x['罩杯区']:7.4f} {x['下扒区']:7.4f}")

    json.dump(rows, open("calibration/regions_report.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存 calibration/regions_report.json")


if __name__ == "__main__":
    main()

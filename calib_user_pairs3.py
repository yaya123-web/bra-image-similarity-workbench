# -*- coding: utf-8 -*-
"""第三轮：只留「涂底部文案条」，叠加多窗口，求最优预处理。

前两轮的教训：
    涂文案  → 间隔 0.048(整图) → 0.092  ✔ 有效，因为同款不同文案，文案是纯噪声
    涂 Logo → 间隔掉到 0.015       ✘ 有害，因为品牌标是「不同款」最强的判别证据
    所以：只动文案，别动 Logo。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIP = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")
FILES = [
    CLIP / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",
    CLIP / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",
    CLIP / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",
    CLIP / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",
    CLIP / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",
    CLIP / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",
]
NAMES = ["图1", "图2", "图3", "图4", "图5", "图6"]
LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0}


def strip_caption(im: Image.Image, frac: float = 0.22) -> Image.Image:
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * (1 - frac)), w, h), fill=bg)
    return im


def windows(im: Image.Image) -> list[Image.Image]:
    w, h = im.size
    out = [im]
    for frac, dx, dy in [(0.62, 0, -0.02), (0.50, 0, -0.06), (0.42, 0, -0.04)]:
        s = int(min(w, h) * frac)
        cx, cy = int(w / 2 + w * dx), int(h / 2 + h * dy)
        box = (max(0, cx - s // 2), max(0, cy - s // 2), min(w, cx + s // 2), min(h, cy + s // 2))
        out.append(im.crop(box))
    return out


def main():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    raw = [Image.open(f).convert("RGB") for f in FILES]
    capt = [strip_caption(im) for im in raw]

    def encode(imgs):
        with torch.no_grad():
            inp = proc(images=imgs, return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            f = model.visual_projection(vis.pooler_output)
            return (f / f.norm(p=2, dim=-1, keepdim=True)).cpu().numpy()

    rows = []

    # A 原始整图
    V = encode(raw)
    rows.append(("A 原始整图", V @ V.T))

    # B 只涂文案
    V = encode(capt)
    rows.append(("B 只涂文案", V @ V.T))

    # C 只涂文案 + 4 窗口取最大
    wins = [windows(im) for im in capt]
    nw = [len(w) for w in wins]
    F = encode([im for ws in wins for im in ws])
    spans, at = [], 0
    for n in nw:
        spans.append((at, at + n))
        at += n
    M = np.zeros((6, 6), dtype="float32")
    for i in range(6):
        for j in range(6):
            a, b = F[spans[i][0]:spans[i][1]], F[spans[j][0]:spans[j][1]]
            M[i, j] = float((a @ b.T).max())
    rows.append(("C 只涂文案+多窗口", M))

    # D 只涂文案 + 窗口取平均（更稳，抗单窗口偶然命中）
    M2 = np.zeros((6, 6), dtype="float32")
    for i in range(6):
        for j in range(6):
            a, b = F[spans[i][0]:spans[i][1]], F[spans[j][0]:spans[j][1]]
            M2[i, j] = float((a @ b.T).mean())
    rows.append(("D 只涂文案+窗口均值", M2))

    print(f"\n{'变体':22s} {'同款1-2':>9s} {'不同3-4':>9s} {'不同5-6':>9s} {'间隔':>9s}")
    print("-" * 66)
    for name, Mx in rows:
        pos = Mx[0, 1]
        neg = max(Mx[2, 3], Mx[4, 5])
        print(f"{name:22s} {pos:9.4f} {Mx[2,3]:9.4f} {Mx[4,5]:9.4f} {pos-neg:+9.4f}")

    best = max(rows, key=lambda r: r[1][0, 1] - max(r[1][2, 3], r[1][4, 5]))
    print(f"\n最优：{best[0]}")

    print(f"\n===== {best[0]} 全 15 对 =====")
    Mx = best[1]
    for i in range(6):
        for j in range(i + 1, 6):
            k = LABELS.get((i, j))
            tag = "同款" if k == 1 else ("不同" if k == 0 else "—")
            print(f"   {NAMES[i]}-{NAMES[j]}  {Mx[i,j]:.4f}  {tag}")


if __name__ == "__main__":
    main()

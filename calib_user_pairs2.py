# -*- coding: utf-8 -*-
"""第二轮：在「涂掉文案」基础上再叠加 多窗口取最大 / 涂 Logo，看间隔能拉多开。

思路：
    同款不同构图 —— 总存在某个窗口两边都对得上 → 取窗口组合的最大值，同款分会上去
    不同款       —— 任何窗口都对不上 → 最大值也上不去
    这正是 product-retrieval 里的 multi-crop max-pooling。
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


def bg_color(im: Image.Image):
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.06)))).convert("RGB")).reshape(-1, 3)
    return tuple(int(v) for v in np.median(strip, axis=0))


def clean(im: Image.Image) -> Image.Image:
    """涂掉底部文案条 22% + 左上角 Logo 18%×14%。"""
    im = im.copy()
    w, h = im.size
    bg = bg_color(im)
    d = ImageDraw.Draw(im)
    d.rectangle((0, int(h * 0.78), w, h), fill=bg)
    d.rectangle((0, 0, int(w * 0.30), int(h * 0.16)), fill=bg)
    return im


def windows(im: Image.Image) -> list[Image.Image]:
    """一组覆盖产品主体的裁切窗口。"""
    w, h = im.size
    out = []
    for frac, dx, dy in [
        (0.62, 0.00, -0.02),
        (0.50, 0.00, -0.06),
        (0.42, 0.00, -0.04),
        (0.55, -0.08, -0.02),
        (0.55, 0.08, -0.02),
    ]:
        s = int(min(w, h) * frac)
        cx = int(w / 2 + w * dx)
        cy = int(h / 2 + h * dy)
        box = (max(0, cx - s // 2), max(0, cy - s // 2), min(w, cx + s // 2), min(h, cy + s // 2))
        if box[2] - box[0] >= 64 and box[3] - box[1] >= 64:
            out.append(im.crop(box))
    out.append(im)
    return out


def main():
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    raw = [Image.open(f).convert("RGB") for f in FILES]
    cleaned = [clean(im) for im in raw]

    def encode(imgs):
        with torch.no_grad():
            inp = proc(images=imgs, return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            f = model.visual_projection(vis.pooler_output)
            return (f / f.norm(p=2, dim=-1, keepdim=True)).cpu().numpy()

    # --- 变体 1：clean 后整图 ---
    V1 = encode(cleaned)
    M1 = V1 @ V1.T

    # --- 变体 2：clean 后多窗口取最大 ---
    wins = [windows(im) for im in cleaned]
    nw = [len(w) for w in wins]
    flat = [im for ws in wins for im in ws]
    F = encode(flat)
    idx, at = [], 0
    for n in nw:
        idx.append((at, at + n))
        at += n
    M2 = np.zeros((6, 6), dtype="float32")
    for i in range(6):
        for j in range(6):
            a, b = F[idx[i][0]:idx[i][1]], F[idx[j][0]:idx[j][1]]
            M2[i, j] = float((a @ b.T).max())

    def report(name, M):
        print(f"\n===== {name} =====")
        for i in range(6):
            for j in range(i + 1, 6):
                k = LABELS.get((i, j))
                if k is None:
                    continue
                print(f"   {NAMES[i]} vs {NAMES[j]}  真实={'同款' if k else '不同款'}  {M[i,j]:.4f}")
        pos = M[0, 1]
        neg = max(M[2, 3], M[4, 5])
        print(f"   → 同款 {pos:.4f}  最高不同款 {neg:.4f}  间隔 {pos-neg:+.4f}")
        return pos - neg

    g1 = report("clean（涂文案+Logo）· 整图", M1)
    g2 = report("clean · 多窗口取最大（6 窗口）", M2)

    print("\n===== 结论 =====")
    print(f"   clean 整图            间隔 {g1:+.4f}")
    print(f"   clean + 多窗口取最大   间隔 {g2:+.4f}   {'✔ 有增益' if g2 > g1 else '✘ 无增益'}")

    print("\n===== clean+多窗口 全 15 对 =====")
    for i in range(6):
        for j in range(i + 1, 6):
            k = LABELS.get((i, j))
            tag = "同款" if k == 1 else ("不同" if k == 0 else "—")
            print(f"   {NAMES[i]}-{NAMES[j]}  {M2[i,j]:.4f}  {tag}")

    np.savez("calibration/user_pairs2.npz", clean_full=M1, clean_multiwin=M2,
             nwin=np.array(nw))
    print("\n已存 calibration/user_pairs2.npz")


if __name__ == "__main__":
    main()

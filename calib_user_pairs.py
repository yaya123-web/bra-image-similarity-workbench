# -*- coding: utf-8 -*-
"""用运营亲自标注的 3 组样例做校准集，验证「整图余弦」到底能不能分开。

标注（运营给的，是金标准）：
    (1,2)  同款     猫人 2件装 粉底液无痕 —— 文案不同：小胸聚拢 / 轻薄透气
    (3,4)  不同款   猫人 灰色三角杯  vs  都市丽人 V型波浪边
    (5,6)  不同款   粉底液光面平铺     vs  猫人针织点胶平铺（构图几乎相同！）

同时测 4 种预处理，看哪一种能把「同款」拉到高于「不同款」：
    full    整图（当前线上用的就是这个）
    center  中心 60% 方形裁切（切掉四周文案/Logo）
    tight   中心 42% 方形裁切（再收紧到杯体）
    nocap   整图但把底部 22% 文案条涂掉
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIP = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")
FILES = [
    CLIP / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",   # 1 猫人2件装 小胸聚拢
    CLIP / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",   # 2 猫人2件装 轻薄透气  ← 与 1 同款
    CLIP / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",   # 3 猫人 灰色三角杯
    CLIP / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",   # 4 都市丽人 V型波浪边  ← 与 3 不同款
    CLIP / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",   # 5 粉底液光面平铺
    CLIP / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",   # 6 猫人针织点胶平铺  ← 与 5 不同款
]
LABELS = [(0, 1, 1), (2, 3, 0), (4, 5, 0)]  # (i, j, 同款?)


def crop_frac(im: Image.Image, frac: float) -> Image.Image:
    w, h = im.size
    s = int(min(w, h) * frac)
    cx, cy = w // 2, h // 2
    # 产品主体在天猫主图里偏上一点，纵轴往中心上抬 4%
    cy = int(cy - h * 0.04)
    box = (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)
    box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
    return im.crop(box)


def mask_caption(im: Image.Image, frac: float = 0.22) -> Image.Image:
    """把底部文案条涂成背景色（取图片顶部 8% 的中位色）。"""
    im = im.copy()
    w, h = im.size
    top = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(top, axis=0))
    d = ImageDraw.Draw(im)
    d.rectangle((0, int(h * (1 - frac)), w, h), fill=bg)
    return im


VARIANTS = {
    "full": lambda im: im,
    "center": lambda im: crop_frac(im, 0.60),
    "tight": lambda im: crop_frac(im, 0.42),
    "nocap": mask_caption,
}


def main():
    missing = [f.name for f in FILES if not f.exists()]
    if missing:
        raise SystemExit("缺图：" + ", ".join(missing))

    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    print("加载模型……")
    model = ChineseCLIPModel.from_pretrained(MODEL).eval()
    proc = ChineseCLIPProcessor.from_pretrained(MODEL)

    raw = [Image.open(f).convert("RGB") for f in FILES]
    for i, im in enumerate(raw, 1):
        print(f"   图{i}  {im.size[0]}x{im.size[1]}")

    dim_names = ["图1", "图2", "图3", "图4", "图5", "图6"]
    results = {}

    for name, fn in VARIANTS.items():
        imgs = [fn(im) for im in raw]
        with torch.no_grad():
            inp = proc(images=imgs, return_tensors="pt")
            vis = model.vision_model(pixel_values=inp["pixel_values"])
            feat = model.visual_projection(vis.pooler_output)
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
            M = (feat @ feat.T).cpu().numpy()
        results[name] = M
        print(f"\n===== 预处理：{name} =====")
        for i, j, same in LABELS:
            s = M[i, j]
            flag = "同款" if same else "不同款"
            ok = "✔" if ((s >= 0.92) == (same == 1)) else "✘"
            print(f"   {dim_names[i]} vs {dim_names[j]}  真实={flag}  相似度={s:.4f}  {ok}")

    print("\n\n===== 汇总：同款对 vs 不同款对（差距越大越好）=====")
    hdr = f"{'预处理':8s} {'同款(1-2)':>10s} {'不同(3-4)':>10s} {'不同(5-6)':>10s} {'最小间隔':>9s} {'能分开?':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for name, M in results.items():
        pos = M[0, 1]
        neg = max(M[2, 3], M[4, 5])
        gap = pos - neg
        print(f"{name:8s} {pos:10.4f} {M[2,3]:10.4f} {M[4,5]:10.4f} {gap:9.4f} "
              f"{'能' if gap > 0 else '不能':>8s}")

    # 全部 15 对的完整矩阵（看整体区分度）
    print("\n===== 全 15 对相似度（整图 vs 中心裁切）=====")
    print(f"{'配对':10s} {'full':>8s} {'center':>8s} {'tight':>8s} {'nocap':>8s}  真实")
    for i in range(6):
        for j in range(i + 1, 6):
            real = "同款" if (i, j) == (0, 1) else ("不同" if (i, j) in ((2, 3), (4, 5)) else "—")
            print(f"图{i+1}-图{j+1}   {results['full'][i,j]:8.4f} {results['center'][i,j]:8.4f} "
                  f"{results['tight'][i,j]:8.4f} {results['nocap'][i,j]:8.4f}  {real}")

    np.save("calibration/user_pairs.npy", np.stack([results[k] for k in VARIANTS]))
    print("\n矩阵已存 calibration/user_pairs.npy")


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""用运营两轮标注的 10 张图（5 组）重新校准分区方案。

运营判定（金标准）：
    (0,1) 同款    猫人2件装 小胸聚拢  vs 猫人2件装 轻薄透气（同款换文案）
    (2,3) 不同款  猫人灰三角杯        vs 都市丽人V型波浪边
    (4,5) 不同款  粉底液光面平铺       vs 猫人针织点胶平铺
    (6,7) 不同款  草本初色抹胸(无肩带)  vs 古今细吊带抹胸   ← 本轮新增
    (8,9) 不同款  奶糖派睡眠内衣(无扣)  vs 猫人哺乳(前中交叉系带)  ← 本轮新增

新增那两组是「难负例」：同品类、同肤色、同构图，只差结构。
现有三区把「有没有肩带」和「杯口U还是V/前中扣」漏掉了，所以选了对比方案：

    A 现有三区  肩带 10-44 / 罩杯 28-76 / 下扒 55-84
    B 四区      三区 + 杯口 32-54 × 20-80
    C 四区      三区 + 前中 28-60 × 33-67（看前中是否有扣/系带）
    D 五区      三区 + 杯口 + 前中
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
CLIPDIR = Path(r"C:\Users\HZ\.workbuddy\clipboard-images")

IMGS = [
    CLIPDIR / "clipboard-2026-12-06T02-26-56-881Z-558a1015.jpg",   # 0 猫人2件装 小胸聚拢
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-60537eec.jpg",   # 1 猫人2件装 轻薄透气
    CLIPDIR / "clipboard-2026-12-06T02-26-56-883Z-ae6733c8.jpg",   # 2 猫人灰三角
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-af575a26.jpg",   # 3 都市丽人波浪
    CLIPDIR / "clipboard-2026-12-06T02-26-56-884Z-9e776e3f.jpg",   # 4 粉底液平铺
    CLIPDIR / "clipboard-2026-12-06T02-26-56-885Z-8fddf505.jpg",   # 5 猫人针织平铺
    CLIPDIR / "clipboard-2026-12-06T05-03-00-679Z-cdc6e74e.jpg",   # 6 草本初色抹胸
    CLIPDIR / "clipboard-2026-12-06T05-03-00-680Z-0716f6c7.jpg",   # 7 古今细吊带抹胸
    CLIPDIR / "clipboard-2026-12-06T05-03-00-681Z-f540079b.jpg",   # 8 奶糖派睡眠
    CLIPDIR / "clipboard-2026-12-06T05-03-00-682Z-ba81558e.jpg",   # 9 猫人哺乳
]
NAMES = ["猫人2件装A", "猫人2件装B", "猫人灰三角", "都市丽人波浪", "粉底液平铺",
         "猫人针织平铺", "草本初色抹胸", "古今细吊带", "奶糖派睡眠", "猫人哺乳"]
LABELS = {(0, 1): 1, (2, 3): 0, (4, 5): 0, (6, 7): 0, (8, 9): 0}

ZONES = {
    "肩带": (0.10, 0.44, 0.15, 0.85),
    "罩杯": (0.28, 0.76, 0.12, 0.88),
    "下扒": (0.55, 0.84, 0.15, 0.85),
    "杯口": (0.30, 0.54, 0.18, 0.82),
    "前中": (0.26, 0.62, 0.32, 0.68),
}

SCHEMES = {
    "A 现有三区": ["肩带", "罩杯", "下扒"],
    "B 三区+杯口": ["肩带", "罩杯", "下扒", "杯口"],
    "C 三区+前中": ["肩带", "罩杯", "下扒", "前中"],
    "D 五区": ["肩带", "罩杯", "下扒", "杯口", "前中"],
    "E 四区(去下扒)": ["肩带", "罩杯", "杯口", "前中"],
}


def strip_caption(im):
    im = im.copy()
    w, h = im.size
    strip = np.array(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(strip, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


def build_collage(im, zones, height=336):
    im = strip_caption(im)
    w, h = im.size
    pieces = []
    for z in zones:
        y1, y2, x1, x2 = ZONES[z]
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
            for i in range(0, len(imgs), 10):
                chunk = imgs[i:i + 10]
                inp = proc(images=chunk, return_tensors="pt")
                vis = model.vision_model(pixel_values=inp["pixel_values"])
                f = model.visual_projection(vis.pooler_output)
                f = f / f.norm(p=2, dim=-1, keepdim=True)
                out.append(f.cpu().numpy())
        return np.vstack(out)

    raw = [Image.open(p).convert("RGB") for p in IMGS]
    for i, im in enumerate(raw):
        print(f"  图{i} {NAMES[i]:14s} {im.size[0]}x{im.size[1]}")

    print("\n" + "=" * 78)
    for name, zones in SCHEMES.items():
        V = encode([build_collage(im, zones) for im in raw])
        M = V @ V.T
        print(f"\n===== {name}（{'+'.join(zones)}）=====")
        ok = 0
        for (i, j), lab in LABELS.items():
            s = float(M[i, j])
            # 同款要求 >=0.92，不同款要求 <0.92
            good = (s >= 0.92) == (lab == 1)
            ok += good
            print(f"   {NAMES[i]:12s}-{NAMES[j]:12s} 真实={'同款' if lab else '不同款'} "
                  f"分数 {s:.4f}  {'✔' if good else '✘ 错判'}")
        print(f"   → 5 组判对 {ok}/5")
        pos = float(M[0, 1])
        negs = [float(M[i, j]) for (i, j), l in LABELS.items() if l == 0]
        print(f"   同款 {pos:.4f}  最高不同款 {max(negs):.4f}  间隔 {pos-max(negs):+.4f}")

    # 全 45 对，看整体分数带
    print("\n\n===== 全 45 对分数分布（A 与 D 对比）=====")
    for name, zones in (("A 现有三区", SCHEMES["A 现有三区"]), ("D 五区", SCHEMES["D 五区"])):
        V = encode([build_collage(im, zones) for im in raw])
        M = V @ V.T
        vals = [float(M[i, j]) for i in range(10) for j in range(i + 1, 10)]
        print(f"   {name:10s} min {min(vals):.4f}  中位 {np.median(vals):.4f}  max {max(vals):.4f}  "
              f"≥0.92 的对数 {sum(1 for v in vals if v >= 0.92)}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""去促销横幅对误判/召回的影响（只读实验，只重编带横幅的图，v4 线上权重）。

横带检测：图像底部 45% 范围内，饱和红/粉/紫占行宽 ≥60%、连续 ≥4% 高度的横带，
          且横带上沿必须是真的边界（其上方几行红色占比 <30%，整张红底的海报不算）；
          → 用横带上方几行的中位色填充（非生成式修补）。
"""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import cv2
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import exp_p2_roi as E  # noqa: E402

WORK = BASE / "p2_work"


def find_band(a: np.ndarray):
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0].astype(np.int16), hsv[..., 1]
    red = ((h <= 12) | (h >= 158)) & (s > 110)
    frac = red.mean(axis=1)
    H = a.shape[0]
    lo = int(H * 0.55)
    best = None
    y = lo + 3
    while y < H:
        if frac[y] >= 0.6:
            y0 = y
            while y < H and frac[y] >= 0.6:
                y += 1
            above_ok = frac[max(0, y0 - 4):y0].max() < 0.3
            if (y - y0) >= 0.04 * H and above_ok and (best is None or y - y0 > best[1] - best[0]):
                best = (y0, y)
        else:
            y += 1
    return best


def strip(im: Image.Image):
    a = np.array(im.convert("RGB"))
    b = find_band(a)
    if not b:
        return im, None
    top = b[0]
    fill = np.median(a[max(0, top - 6):top].reshape(-1, 3), axis=0)
    a[b[0]:b[1]] = fill
    return Image.fromarray(a), b


def main():
    pairs, urls = E.load_pairs_and_images()
    new, bands = {}, {}
    for i, u in enumerate(urls):
        im = E.get_img(u)
        if im is None:
            continue
        s, b = strip(im)
        if b:
            new[i], bands[i] = s, (round(b[0] / im.size[1], 3), round(b[1] / im.size[1], 3))
    print(f"检出横带的图 {len(new)} / {len(urls)}", flush=True)
    tiles = [new[i].resize((240, 240)) for i in list(new)[:16]]
    while len(tiles) < 16:
        tiles.append(Image.new("RGB", (240, 240), "white"))
    mont = Image.new("RGB", (240 * 8, 240 * 2))
    for k, t in enumerate(tiles):
        mont.paste(t, ((k % 8) * 240, (k // 8) * 240))
    mont.save(WORK / "banner_montage.jpg", quality=85)
    json.dump({str(k): v for k, v in bands.items()}, open(WORK / "bands.json", "w"))

    V = {}
    if new:
        import transformers
        m = transformers.AutoModel.from_pretrained(E.MODEL_PRE).eval()
        ck = torch.load(E.CKPT, map_location="cpu")
        m.load_state_dict(ck.get("state", ck), strict=False)
        del ck
        gc.collect()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with torch.no_grad():
            for i, im in new.items():
                x = torch.from_numpy(np.asarray(im.resize((224, 224)), dtype=np.uint8).copy()).permute(2, 0, 1)[None].float() / 255
                h = m(pixel_values=(x - mean) / std).last_hidden_state
                f = h[:, 0, :] + h[:, 1 + E.N_REG:, :].mean(1)
                V[i] = (f / f.norm(dim=-1, keepdim=True))[0].numpy()
    G = np.load(WORK / "g.npy")
    ok = np.load(WORK / "done.npy") & ~np.load(WORK / "bad.npy")
    out = {"own": [], "jst": []}
    for p in pairs:
        if not (ok[p["a"]] and any(ok[b] for b in p["b"])):
            continue
        if p["a"] in V or any(b in V for b in p["b"]):
            va = V.get(p["a"], G[p["a"]])
            before = max(float(G[p["a"]] @ G[b]) for b in p["b"] if ok[b])
            after = max(float(va @ V.get(b, G[b])) for b in p["b"] if ok[b])
            out[p["dom"]].append((p["y"], before, after))
    for dom, thr in (("own", 0.77), ("jst", 0.68)):
        R = np.array(out[dom])
        y, bf, af = R[:, 0], R[:, 1], R[:, 2]
        print(f"\n== {dom.upper()} 至少一侧去横幅的 {len(R)} 对（同款 {int(y.sum())}） ==")
        print(f"  不同款：误判 {100*(bf[y==0]>=thr).mean():.1f}% → {100*(af[y==0]>=thr).mean():.1f}%；分中位 {np.median(bf[y==0]):.3f} → {np.median(af[y==0]):.3f}")
        print(f"  同款：  召回 {100*(bf[y==1]>=thr).mean():.1f}% → {100*(af[y==1]>=thr).mean():.1f}%；分中位 {np.median(bf[y==1]):.3f} → {np.median(af[y==1]):.3f}")


if __name__ == "__main__":
    main()

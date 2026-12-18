# -*- coding: utf-8 -*-
"""验收集：用户给的 8 张图（4 对同款）逐对打分，诊断每对卡在哪个因素上（只读）。

变体：v4 整图 / 原始 DINOv3 整图 / 去色(灰度) / 去底部促销横幅 / 原始模型 patch 局部匹配。
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import cv2
import torch
from PIL import Image

torch.set_num_threads(4)
BASE = Path(__file__).resolve().parent
MODEL_PRE = r"C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
N_REG = 4
SRC = Path(os.path.expanduser("~/.workbuddy/clipboard-images"))
FILES = ["905Z-7f382ce2.jpg", "908Z-95250a7a.png", "916Z-32777e54.jpg", "921Z-70215d03.jpg",
         "923Z-6baa8066.jpg", "933Z-4dca6164.jpg", "936Z-5d72fe2d.jpg", "940Z-99e36f1d.jpg"]
NAMES = ["1 都市丽人棕(横幅)", "2 酒红扭结", "3 南极人棕蕾丝", "4 棕蕾丝双细带", "5 猫人草地多件", "6 白色波点碎花",
         "7 都市丽人挂脖(横幅)", "8 猫人细带打孔"]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def strip_banner(im: Image.Image):
    """底部促销横带：饱和的红/粉/紫占行宽 ≥60% 且贴着底边的连续行 → 用横带上方几行的中位色填充。"""
    a = np.array(im.convert("RGB"))
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0].astype(np.int16), hsv[..., 1]
    red = ((h <= 12) | (h >= 158)) & (s > 110)
    frac = red.mean(axis=1)
    H = a.shape[0]
    y = H - 1
    while y >= 0 and frac[y] >= 0.6:
        y -= 1
    top = y + 1
    if H - top >= 0.04 * H and top >= 0.6 * H:
        fill = np.median(a[max(0, top - 6):top].reshape(-1, 3), axis=0)
        a[top:] = fill
        return Image.fromarray(a), round((H - top) / H, 3)
    return im, 0.0


def gray(im):
    sq = im.resize((224, 224))
    return Image.merge("RGB", [sq.convert("L")] * 3)


def load(ckpt: str | None):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(MODEL_PRE).eval()
    if ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        st = ck.get("state", ck) if isinstance(ckpt, str) and isinstance(ck, dict) else ck
        m.load_state_dict(st, strict=False)
        del ck, st
    gc.collect()
    for p in m.parameters():
        p.requires_grad = False
    return m


@torch.no_grad()
def enc(model, ims, want_tokens=False):
    x = torch.stack([torch.from_numpy(np.asarray(im.resize((224, 224)), dtype=np.uint8).copy()).permute(2, 0, 1)[None].float() / 255 for im in ims])[:, 0]
    h = model(pixel_values=(x - MEAN) / STD).last_hidden_state
    p = h[:, 1 + N_REG:, :]
    g = h[:, 0, :] + p.mean(1)
    g = (g / g.norm(dim=-1, keepdim=True)).numpy()
    if not want_tokens:
        return g, None
    t = (p / p.norm(dim=-1, keepdim=True)).numpy().astype(np.float32)
    return g, t


def ptop(ta, tb):
    s = ta @ tb.T
    ab, ba = s.max(1), s.max(0)
    k = int(max(3, round(0.15 * min(len(ab), len(ba)))))
    return float((np.sort(ab)[-k:].mean() + np.sort(ba)[-k:].mean()) / 2)


ims = [Image.open(SRC / ("clipboard-2026-12-18T06-21-07-" + f)).convert("RGB") for f in FILES]
for n, im in zip(NAMES, ims):
    a = np.asarray(im.resize((32, 32))).reshape(-1, 3).mean(0)
    print(f"{n:22s} {im.size[0]}x{im.size[1]}  均色 RGB {a.astype(int).tolist()}")
stripped, ratios = zip(*[strip_banner(im) for im in ims])
print("自动去横幅比例:", dict(zip([n[:1] for n in NAMES], ratios)))
# 诊断用：图1 的粉色横幅没有贴到底边，自动检测漏掉；手动指定范围（占高度比例）验证横幅的影响
MANUAL = {0: (0.83, 1.0), 6: (0.90, 1.0)}
manual = []
for i, im in enumerate(ims):
    if i in MANUAL:
        a = np.array(im.convert("RGB")); H = a.shape[0]; top = int(H * MANUAL[i][0])
        fill = np.median(a[top - 6:top].reshape(-1, 3), axis=0); a[top:] = fill
        manual.append(Image.fromarray(a))
    else:
        manual.append(im)

grays = [gray(im) for im in ims]
res = {}
m = load(str(BASE / "finetuned_gpu_best_v4.pt"))
res["v4 整图（线上）"] = enc(m, ims)[0]
res["v4 去色"] = enc(m, grays)[0]
res["v4 去横幅"] = enc(m, stripped)[0]
res["v4 手动去横幅"] = enc(m, manual)[0]
del m; gc.collect()
m = load(None)
gb, tb = enc(m, ims, want_tokens=True)
res["原始 整图"] = gb
res["原始 去色"] = enc(m, grays)[0]
res["原始 去横幅"] = enc(m, stripped)[0]
res["原始 手动去横幅"] = enc(m, manual)[0]
_, tb_s = enc(m, manual, want_tokens=True)
# 与全量实验同口径的掩码内 patch 特征（供融合模型使用）
sys.path.insert(0, str(BASE))
import exp_p2_roi as E  # noqa: E402
mk = E.Masker()
CB = np.stack([mk(im.resize((224, 224)))[1] for im in ims])
feats = []
# 逐图保存特征，供融合模型对 8 张图的两两组合打分
mb_vec = []
for i in range(8):
    c = CB[i] >= 0.4
    v = tb[i][c.ravel()].mean(0); mb_vec.append(v / np.linalg.norm(v))
np.savez(BASE / "p2_work" / "imgs8.npz", g_v4=res["v4 整图（线上）"], g_base=gb, mB_vec=np.stack(mb_vec),
         tok=np.array([tb[i][(CB[i] >= 0.4).ravel()] for i in range(8)], dtype=object), names=np.array(NAMES))
for i, j in PAIRS:
    ca, cb = CB[i] >= 0.4, CB[j] >= 0.4
    ta, tb_ = tb[i][ca.ravel()], tb[j][cb.ravel()]
    mm = float(ta.mean(0) @ tb_.mean(0) / (np.linalg.norm(ta.mean(0)) * np.linalg.norm(tb_.mean(0))))
    feats.append({"name": f"{NAMES[i][:1]}-{NAMES[j][:1]}", "g_v4": float(res["v4 整图（线上）"][i] @ res["v4 整图（线上）"][j]),
                  "g_base": float(gb[i] @ gb[j]), "mB_base": mm, "pB_base": ptop(ta, tb_)})
import json  # noqa: E402
(BASE / "p2_work" / "pairs8.json").write_text(json.dumps(feats, ensure_ascii=False, indent=1), encoding="utf-8")
del m; gc.collect()

print("\n同款对得分（线上判定线：我店 0.77 / 聚水潭 0.68）")
print(f"{'方案':18s}" + "".join(f"{NAMES[a][:1]}-{NAMES[b][:1]}      " for a, b in PAIRS) + "  非同款12对 均值/最高")
for k, G in res.items():
    same = [float(G[a] @ G[b]) for a, b in PAIRS]
    cross = [float(G[i] @ G[j]) for i in range(8) for j in range(i + 1, 8) if (i, j) not in PAIRS]
    print(f"{k:18s}" + "".join(f"{v:.3f}{'过' if v >= 0.77 else '  '} " for v in same) + f"  {np.mean(cross):.3f} / {np.max(cross):.3f}")
print("\n原始模型 patch 局部匹配")
print(f"{'整图':18s}" + "".join(f"{ptop(tb[a], tb[b]):.3f}    " for a, b in PAIRS))
print(f"{'手动去横幅后':18s}" + "".join(f"{ptop(tb_s[a], tb_s[b]):.3f}    " for a, b in PAIRS))

# -*- coding: utf-8 -*-
"""DINOv2 池化方式对比：CLS vs 中心 patch 平均

问题：营销海报的四周压满文字，CLS token 是整图池化，会被文字带偏。
（实测 SecretWorld 那张赵今麦海报，在我店池里最高只有 0.6686）

思路：DINOv2 输出 16×16=256 个 patch token，只对**中心区域**做平均池化，
四周的文字/色块不参与。不用裁图，也不损失边缘产品细节。

对比：
    A CLS（现在线上）
    B 中心 8×8 patch 平均（去掉四周各 25%）
    C 中心 10×10 patch 平均（去掉四周各 19%）
    D 全部 16×16 patch 平均
    E CLS 与中心 patch 各半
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
import calib_dinov2 as cd  # noqa: E402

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

imgs, labels = [], []
for v, ua, ub in pairs:
    a, b = cd.grab(ua), cd.grab(ub)
    if a is None or b is None:
        continue
    imgs.append(cd.prepare(a).resize((256, 256), cd.Image.LANCZOS))
    imgs.append(cd.prepare(b).resize((256, 256), cd.Image.LANCZOS))
    labels.append(v)

proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()

print("编码…")
feats = {"cls": [], "c8": [], "c10": [], "all": []}
with torch.no_grad():
    for n in range(0, len(imgs), 8):
        batch = imgs[n:n + 8]
        inp = proc(images=batch, return_tensors="pt")
        out = model(**inp)
        cls = out.pooler_output                                   # (B,768)
        patches = out.last_hidden_state[:, 1:, :]                 # (B,256,768)
        B = patches.shape[0]
        grid = patches.reshape(B, 16, 16, -1)

        def pool(sl):
            v = grid[:, sl, sl, :].mean(dim=(1, 2))
            return v / v.norm(p=2, dim=-1, keepdim=True)

        c8 = pool(slice(4, 12))
        c10 = pool(slice(3, 13))
        allp = patches.mean(dim=1)
        allp = allp / allp.norm(p=2, dim=-1, keepdim=True)
        feats["cls"].append(cls / cls.norm(p=2, dim=-1, keepdim=True))
        feats["c8"].append(c8)
        feats["c10"].append(c10)
        feats["all"].append(allp)

F = {k: torch.cat(v).numpy().astype("float32") for k, v in feats.items()}
F["mix"] = (F["cls"] + F["c10"]) / 2
F["mix"] = F["mix"] / np.linalg.norm(F["mix"], axis=1, keepdims=True)


def auc(p, n):
    a = np.concatenate([p, n])
    o = np.argsort(a)
    rk = np.empty(len(a))
    rk[o] = np.arange(1, len(a) + 1)
    return (rk[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


lab = np.array([x == "same" for x in labels])
print(f"\n{'方案':<24}{'同款min':>9}{'同款中位':>10}{'不同款max':>10}{'不同款中位':>11}{'间隔':>9}{'AUC':>8}")
for name, key in (("A CLS（线上）", "cls"),
                  ("B 中心 8×8", "c8"),
                  ("C 中心 10×10", "c10"),
                  ("D 全部 16×16", "all"),
                  ("E CLS+中心10 各半", "mix")):
    V = F[key]
    s = np.array([float(np.dot(V[2 * i], V[2 * i + 1])) for i in range(len(labels))])
    p, n = s[lab], s[~lab]
    print(f"{name:<24}{p.min():>9.4f}{np.median(p):>10.4f}{n.max():>10.4f}"
          f"{np.median(n):>11.4f}{p.min()-n.max():>+9.4f}{auc(p, n):>8.4f}")

json.dump({"labels": labels.tolist(),
           "scores": {k: [float(np.dot(F[k][2*i], F[k][2*i+1])) for i in range(len(labels))]
                      for k in F}},
          open("calibration/pool_compare.json", "w", encoding="utf-8"), indent=1)
print("\n已存 calibration/pool_compare.json")

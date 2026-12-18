# -*- coding: utf-8 -*-
"""C-RADIOv4 细分对撞：拆开 summary 的两个 CLS，找最适合"同款不同图"的维度。

summary (2304) = [SigLIP2-g CLS 1152 | DINOv3-7B CLS 1152]
测：
  A SIG  = summary[:, :1152]  纯语义（同概念不同拍法）
  B DINO = summary[:, 1152:]  纯视觉（同款/盗图）
  C 两者拼接（默认 summary）
  D 加权融合 α*SIG + (1-α)*DINO，扫 α
  E DINOv2 patch-mean（当前线上基线）

金标准 70 条 + 额外标注：把"同款但低分"的 9 条单列为 hard positives，
看哪个模型能把它们拉起来——这才是运营说"不精准"的真正痛点。
"""
from __future__ import annotations
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")

import numpy as np
import torch
import yaml, pymysql
from transformers import AutoImageProcessor, Dinov2Model, AutoModel, CLIPImageProcessor
import calib_cradio as cc


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return 0.5
    return sum(1 for a in pos for b in neg if a > b) / (len(pos) * len(neg))


def norm(v):
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v)


def report(name, s, y, detail=False):
    a = auc(s, y)
    s = np.array(s); y = np.array(y)
    pos_min = float(s[y == 1].min()); neg_max = float(s[y == 0].max())
    # 在"同款召回率"和"精确率"之间取平衡：找让 (同款>阈值 的比例) 最接近真实比例的阈值
    best = (0, 0)
    for t in np.linspace(0.60, 0.995, 160):
        tp = int(((s >= t) & (y == 1)).sum()); fp = int(((s >= t) & (y == 0)).sum())
        prec = tp / max(1, tp + fp); rec = tp / max(1, (y == 1).sum())
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best[1]:
            best = (float(t), float(f1))
    print(f"{name:<30} AUC={a:.4f} 同款min={pos_min:.3f} 不同款max={neg_max:.3f} "
          f"最优F1={best[1]:.3f}@阈值{best[0]:.3f}")
    return {"name": name, "auc": round(a, 4), "pos_min": round(pos_min, 4),
            "neg_max": round(neg_max, 4), "best_thr": best[0], "best_f1": round(best[1], 4)}


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url, own_img_url, verdict
                       FROM yingd.selection_calib_pairs
                       WHERE index_version='dinov2-pm-20261208' AND verdict IN ('same','diff')
                         AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
        rows = cur.fetchall()
    c.close()
    pairs = []
    for r in rows:
        try:
            pairs.append((cc.fetch(r["market_img_url"]), cc.fetch(r["own_img_url"]),
                          1 if r["verdict"] == "same" else 0))
        except Exception:
            pass
    labels = [p[2] for p in pairs]
    print(f"金标准 {len(pairs)} 对")

    # 加载两个模型
    dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    radio = AutoModel.from_pretrained("models/C-RADIOv4-SO400M", trust_remote_code=True).eval()
    rp = CLIPImageProcessor.from_pretrained("models/C-RADIOv4-SO400M")

    def enc_dino(im):
        with torch.no_grad():
            o = dino(**dp(images=[im], return_tensors="pt"))
            f = o.last_hidden_state[:, 1:, :].mean(dim=1)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.numpy()[0].astype("float32")

    def enc_radio(im):
        with torch.no_grad():
            x = rp(images=[im], return_tensors="pt", do_resize=True)["pixel_values"]
            summ = radio(x)[0].numpy()[0].astype("float32")
        return summ

    Vd2a, Vd2b, Vra, Vrb = [], [], [], []
    for a, b, _ in pairs:
        Vd2a.append(enc_dino(a)); Vd2b.append(enc_dino(b))
        Vra.append(enc_radio(a)); Vrb.append(enc_radio(b))

    results = []
    # 基线
    results.append(report("DINOv2 patch-mean (基线)",
                          [float(x @ y) for x, y in zip(Vd2a, Vd2b)], labels))

    # SIG / DINO 两个 CLS 拆开 + 拼接
    for name, sl in [("C-RADIOv4 SIG(语义)", slice(0, 1152)),
                     ("C-RADIOv4 DINO(视觉)", slice(1152, 2304)),
                     ("C-RADIOv4 拼接(summary)", slice(None))]:
        va = [norm(v[sl]) for v in Vra]; vb = [norm(v[sl]) for v in Vrb]
        results.append(report(name, [float(x @ y) for x, y in zip(va, vb)], labels))

    # 加权融合：先各自 L2，再按 α 加权后重新 L2
    sa = [norm(v[:1152]) for v in Vra]; sb = [norm(v[:1152]) for v in Vrb]
    da = [norm(v[1152:]) for v in Vra]; db = [norm(v[1152:]) for v in Vrb]
    for alpha in (0.25, 0.5, 0.75):
        fa = [norm(alpha * x + (1 - alpha) * y) for x, y in zip(sa, da)]
        fb = [norm(alpha * x + (1 - alpha) * y) for x, y in zip(sb, db)]
        results.append(report(f"C-RADIOv4 融合 α={alpha}",
                              [float(x @ y) for x, y in zip(fa, fb)], labels))

    json.dump({"n": len(pairs), "results": results},
              open("calibration/cradio_compare_v2.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已写 calibration/cradio_compare_v2.json")


if __name__ == "__main__":
    main()

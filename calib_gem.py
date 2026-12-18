# -*- coding: utf-8 -*-
"""验证运营给的 CLS+GeM 编码是否优于当前的融合口径。

运营方案（2026-12-11）：
  DINOv3 ViT-L/16：CLS + GeM(patch) 拼接后 L2 → 2048 维
  区分同款不同款时融合 SigLIP2（0.6:0.4）→ 3200 维
  不要只取 CLS —— 局部工艺细节（压合线、包边）在 patch 里

本机无 DINOv3，用 C-RADIOv4（内含 DINOv3-7B 视觉 CLS + SigLIP2 语义 CLS）替代：
  视觉路：DINO_CLS(1152) + GeM(spatial, p=3)(1152) → 2304 维
  语义路：SIG_CLS(1152)
  方案A 当前：norm(0.25*SIG + 0.75*DINO_CLS)         1152维
  方案B 视觉增强：norm(concat(DINO_CLS, GeM))         2304维
  方案C 全融合：norm(concat(0.6*视觉增强, 0.4*SIG))   3456维

金标准 70 条，AUC 对比。
"""
from __future__ import annotations
import os, sys, json
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F, yaml, pymysql
from transformers import AutoModel, CLIPImageProcessor
import calib_cradio as cc


def gem(x, p=3.0, eps=1e-6):
    """GeM 池化: x (B,N,D) → (B,D)"""
    return F.avg_pool1d((x.clamp(min=eps) ** p).transpose(1, 2), x.shape[1]).squeeze(-1) ** (1.0 / p)


def norm(v):
    v = np.asarray(v, dtype="float32")
    return v / np.linalg.norm(v)


def auc(s, y):
    p = [a for a, l in zip(s, y) if l == 1]
    n = [a for a, l in zip(s, y) if l == 0]
    return sum(1 for a in p for b in n if a > b) / max(1, len(p) * len(n))


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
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
    y = [p[2] for p in pairs]
    print(f"金标准 {len(pairs)} 对")

    m = AutoModel.from_pretrained("models/C-RADIOv4-SO400M", trust_remote_code=True).eval()
    proc = CLIPImageProcessor.from_pretrained("models/C-RADIOv4-SO400M")

    def enc(im):
        with torch.no_grad():
            x = proc(images=[im], return_tensors="pt", do_resize=True)["pixel_values"]
            summ, spatial = m(x)
        sig = F.normalize(summ[:, :1152], p=2, dim=-1)[0]      # 语义 CLS
        dino = F.normalize(summ[:, 1152:], p=2, dim=-1)[0]     # 视觉 CLS
        g = F.normalize(gem(spatial, p=3.0)[0], p=2, dim=-1)   # patch GeM
        return sig.numpy().astype("float32"), dino.numpy().astype("float32"), g.numpy().astype("float32")

    S, D, G = [], [], []
    for a, b, _ in pairs:
        sa, da, ga = enc(a)
        sb, db, gb = enc(b)
        S.append((sa, sb)); D.append((da, db)); G.append((ga, gb))

    # 方案A 当前
    a_scores = [float(norm(0.25 * x + 0.75 * y) @ norm(0.25 * u + 0.75 * v))
                for (x, u), (y, v) in zip(S, D)]
    print(f"A 当前(语义.25+视觉CLS.75)     AUC={auc(a_scores,y):.4f}")

    # 方案B 视觉 CLS+GeM
    b_scores = [float(norm(np.concatenate([x, g])) @ norm(np.concatenate([y, h])))
                for (x, y), (g, h) in zip(D, G)]
    print(f"B 视觉CLS+GeM(2304)             AUC={auc(b_scores,y):.4f}")

    # 方案C 视觉增强 + 语义 (0.6:0.4)
    c_scores = [float(norm(np.concatenate([0.6*x, 0.6*g, 0.4*s])) @
                      norm(np.concatenate([0.6*y, 0.6*h, 0.4*t])))
                for (x, y), (g, h), (s, t) in zip(D, G, S)]
    print(f"C 视觉CLS+GeM + 语义(0.6:0.4)   AUC={auc(c_scores,y):.4f}")

    # 方案D GeM only
    d_scores = [float(norm(g) @ norm(h)) for g, h in G]
    print(f"D GeM only(1152)                AUC={auc(d_scores,y):.4f}")

    # 方案E 视觉CLS only（对照）
    e_scores = [float(norm(x) @ norm(y)) for x, y in D]
    print(f"E 视觉CLS only(1152)            AUC={auc(e_scores,y):.4f}")

    json.dump({"n": len(pairs), "auc": {"A_current": auc(a_scores, y), "B_vis_cls_gem": auc(b_scores, y),
               "C_full": auc(c_scores, y), "D_gem_only": auc(d_scores, y), "E_cls_only": auc(e_scores, y)}},
              open("calibration/gem_compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

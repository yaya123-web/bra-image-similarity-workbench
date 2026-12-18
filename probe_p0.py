# -*- coding: utf-8 -*-
"""P0 验证：去文字 + 主体 + 包边色 + 局部 patch 匹配，能不能把难例拉开。

为什么先做这个
--------------
运营 2026-12-14 给了完整的七步方案，并明确「P0 最重要，先不要急着微调」。
在动主索引之前，先用库里已有的 1063 条人工判定（269 同款 / 794 不同款）
量一遍每个特征的判别力（AUC）。分得开才值得集成，分不开说明口径要重新对齐。

四条特征（都只用图，不用文字）
------------------------------
1. global : DINOv3 整图向量（CLS+patch均值）余弦 —— 现行做法，做基线
2. patch  : patch token 双向最近邻命中率（对应「线条/走线」）
3. dedge  : 包边的色差 ΔE（Lab）—— 撞色包边即不同款（对应「包边」）
4. fused  : 按运营给的先验权重重归一化后融合

去文字：复用 build_texture.prepare（裁主体框 + 涂抹底部营销文案条）。

用法
----
    python probe_p0.py --pairs 400
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
import build_texture as bt            # fetch / prepare
import server as S                    # 数据库
from build_index_dinov3 import DinoV3Encoder, N_REGISTER  # noqa: E402
from sam2_mask import SamMasker, largest_cc, fill_holes  # noqa: E402

BASE = Path(__file__).resolve().parent
CACHE = BASE / "p0_cache"
OUT = BASE / "p0_report.json"


# ---------------------------------------------------------------- 取图
def load_img(url: str) -> Image.Image | None:
    key = CACHE / (str(abs(hash(url))) + ".jpg")
    if key.exists():
        try:
            return Image.open(key).convert("RGB")
        except Exception:
            pass
    for _ in range(2):
        try:
            data = bt.fetch(url)
            im = bt.prepare(data)          # 已裁主体框 + 去底部文案
            CACHE.mkdir(exist_ok=True)
            im.convert("RGB").save(key, quality=90)
            return im
        except Exception:
            time.sleep(0.3)
    return None


# ---------------------------------------------------------------- 包边
def _to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB(0-255) -> CIE Lab(D65)，用于算 ΔE。"""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def edge_band(im: Image.Image, mask: np.ndarray | None = None, ring_px: int = 4):
    """主体轮廓内环带 -> 两簇颜色 Lab + 次色占比 + 带宽。

    mask 为空时退回「背景色阈值」近似（旧做法）；传了 SAM2 真 mask 就用它，
    环带只取主体轮廓内侧 ring_px 像素，背景/阴影混不进来。
    """
    a = np.asarray(im.convert("RGB").resize((224, 224)))
    if mask is None:
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(a.astype(np.float64) - bg, axis=2)
        mask = dist > max(14.0, float(np.percentile(dist, 55)))
    else:
        mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((224, 224), Image.NEAREST)) > 127
    mimg = Image.fromarray((mask * 255).astype(np.uint8))
    mimg = mimg.filter(ImageFilter_max(3))
    inner = np.asarray(mimg.filter(ImageFilter_min(ring_px * 2 + 1))) > 127
    ring = mask & ~inner
    px = a[ring].reshape(-1, 3)
    if px.shape[0] < 40:
        return None
    # 两簇（简单 2-means，固定初值避免随机）
    c0, c1 = px[px.sum(axis=1).argmin()].astype(float), px[px.sum(axis=1).argmax()].astype(float)
    for _ in range(8):
        d0 = ((px - c0) ** 2).sum(axis=1)
        d1 = ((px - c1) ** 2).sum(axis=1)
        g0, g1 = px[d0 <= d1], px[d1 < d0]
        if len(g0) == 0 or len(g1) == 0:
            break
        c0, c1 = g0.mean(axis=0), g1.mean(axis=0)
    n0, n1 = int((d0 <= d1).sum()), int((d1 < d0).sum())
    minor = min(n0, n1) / max(1, n0 + n1)
    order = 0 if n0 >= n1 else 1
    lab = _to_lab(np.array([c0, c1]))
    return {"lab": lab, "main": order, "minor": float(minor),
            "band": int(ring.sum()), "w": int(im.size[0])}


def ImageFilter_max(k: int):
    from PIL import ImageFilter
    return ImageFilter.MaxFilter(k)


def ImageFilter_min(k: int):
    from PIL import ImageFilter
    return ImageFilter.MinFilter(k)


def edge_pair(fa, fb) -> float:
    """包边相似度：主色 ΔE 越小越像；一方有撞色包边、另一方没有 → 直接压低。"""
    if fa is None or fb is None:
        return float("nan")
    dE = float(np.linalg.norm(fa["lab"][0] - fb["lab"][0]))
    # 撞色冲突：一方次色占比够高、另一方几乎没有
    conflict = (fa["minor"] > 0.05) != (fb["minor"] > 0.05)
    # ΔE 0..60 映射到 1..0，冲突再扣 0.35
    s = max(0.0, 1.0 - dE / 60.0)
    if conflict and dE > 12:
        s *= 0.55
    return float(s)


# ---------------------------------------------------------------- patch
class Tok:
    def __init__(self, threads: int = 8):
        import torch
        self.torch = torch
        enc = DinoV3Encoder("cpu", threads)
        self.model, self.proc, self.device = enc.model, enc.proc, enc.device

    def tokens(self, im: Image.Image) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = self.proc(images=[im], return_tensors="pt")["pixel_values"].to(self.device)
            h = self.model(pixel_values=x).last_hidden_state
            p = h[:, 1 + N_REGISTER:, :][0]                 # (196, 1024)
            p = p / p.norm(p=2, dim=-1, keepdim=True)
        return p.cpu().numpy().astype("float32")


def patch_pair(pa: np.ndarray, pb: np.ndarray) -> float:
    """双向最近邻命中率：结构/走线位置对得上才算相似。"""
    s = pa @ pb.T                       # (196, 196)
    ab, ba = s.argmax(axis=1), s.argmax(axis=0)
    m = np.arange(pb.shape[0])
    mutual = (ba[ab] == m).mean()
    return float(mutual)


# ---------------------------------------------------------------- 评估
def auc(y: np.ndarray, s: np.ndarray) -> float:
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype="float64")
    ranks[order] = np.arange(1, len(s) + 1)
    pos, neg = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-sam", action="store_true", help="包边用旧近似（无 mask）")
    args = ap.parse_args()

    data = S.rows_simple(
        """SELECT market_img_url AS a, own_img_url AS b, verdict
           FROM yingd.selection_calib_pairs
           WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL
             AND own_img_url IS NOT NULL""") if hasattr(S, "rows_simple") else None
    if data is None:
        import pymysql
        my = S.CFG["mysql"]
        c = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                            password=my["password"], charset="utf8mb4",
                            cursorclass=pymysql.cursors.DictCursor)
        with c.cursor() as cur:
            cur.execute("""SELECT market_img_url AS a, own_img_url AS b, verdict
                           FROM yingd.selection_calib_pairs
                           WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL
                             AND own_img_url IS NOT NULL""")
            data = cur.fetchall()
        c.close()
    print(f"可用判定 {len(data)} 对", flush=True)

    random.seed(args.seed)
    same = [d for d in data if d["verdict"] == "same"]
    diff = [d for d in data if d["verdict"] != "same"]
    n_same = min(len(same), args.pairs // 2)
    n_diff = min(len(diff), args.pairs - n_same)
    sample = random.sample(same, n_same) + random.sample(diff, n_diff)
    random.shuffle(sample)
    print(f"抽样 {len(sample)} 对（same {n_same} / diff {n_diff}）", flush=True)

    tok = Tok(args.threads)
    masker = SamMasker(threads=args.threads) if not args.no_sam else None
    ys, g_scores, p_scores, e_scores = [], [], [], []
    rows_out = []
    t0 = time.time()
    for i, d in enumerate(sample, 1):
        ia, ib = load_img(d["a"]), load_img(d["b"])
        if ia is None or ib is None:
            continue
        ta, tb = tok.tokens(ia), tok.tokens(ib)
        g = float((ta.mean(axis=0) / (np.linalg.norm(ta.mean(axis=0)) + 1e-9))
                  @ (tb.mean(axis=0) / (np.linalg.norm(tb.mean(axis=0)) + 1e-9)))
        ys.append(1 if d["verdict"] == "same" else 0)
        g_scores.append(g)
        p_val = patch_pair(ta, tb)
        p_scores.append(p_val)
        if masker is not None:
            ma = fill_holes(largest_cc(masker.mask(ia)))
            mb = fill_holes(largest_cc(masker.mask(ib)))
        else:
            ma = mb = None
        e_val = edge_pair(edge_band(ia, ma), edge_band(ib, mb))
        e_scores.append(e_val)
        rows_out.append({"a": d["a"], "b": d["b"], "verdict": d["verdict"],
                         "global": float(g), "patch": float(p_val), "edge": float(e_val)})
        if i % 40 == 0:
            print(f"  {i}/{len(sample)}  {(time.time()-t0)/i:.2f}s/对", flush=True)

    y = np.array(ys)
    G, P, E = np.array(g_scores), np.array(p_scores), np.array(e_scores)
    rep = {
        "n": int(len(y)), "same": int(y.sum()), "diff": int(len(y) - y.sum()),
        "auc": {"global": auc(y, G), "patch": auc(y, P), "edge": auc(y, E)},
        "means": {"global_same": float(np.nanmean(G[y == 1])),
                  "global_diff": float(np.nanmean(G[y == 0])),
                  "patch_same": float(np.nanmean(P[y == 1])),
                  "patch_diff": float(np.nanmean(P[y == 0])),
                  "edge_same": float(np.nanmean(E[y == 1])),
                  "edge_diff": float(np.nanmean(E[y == 0]))},
    }
    # 融合：按运营先验（包边0.30/线条0.15/全局0.15 中可算的三项）重归一化
    w = {"edge": 0.30, "patch": 0.15, "global": 0.15}
    tot_w = sum(w.values())
    fused = (w["edge"] * np.nan_to_num(E, nan=np.nanmean(E))
             + w["patch"] * P + w["global"] * G) / tot_w
    rep["auc"]["fused"] = auc(y, fused)
    rep["weights"] = w
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    # 逐对分数落盘，给「用标注拟合权重」用（第 8 步）
    import csv as _csv
    with open(BASE / "p0_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = _csv.DictWriter(f, fieldnames=["a", "b", "verdict", "global", "patch", "edge"])
        w.writeheader()
        w.writerows(rows_out)
    print("逐对分数已写 p0_pairs.csv", len(rows_out))
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

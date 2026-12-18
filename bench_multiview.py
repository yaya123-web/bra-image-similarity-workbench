# -*- coding: utf-8 -*-
"""多视角实验：验证「一张图生成多个裁剪视角、比对时取 max」能不能提升同款召回。

背景：
    我店（ODS 70,149 个商品）里 99.7% 只有一张主图，市场三张表也都只有一张。
    所以真正的「多图」拿不到，只能对同一张主图做视角变体。
    要回答的问题是：视角变体能不能解决「同款不同色 + 构图不同」的漏判。

判据：
    同款对的相似分下限能不能抬起来，同时不同款对的上限不跟着涨。
    如果两者一起涨，等于没进步。

用法：
    set HF_ENDPOINT=https://hf-mirror.com
    .venv\\Scripts\\python.exe bench_multiview.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CAL = ROOT / "calibration"
sys.path.insert(0, str(ROOT))
from build_index import Encoder  # noqa: E402


# ---------------------------------------------------------------- 视角生成
def views(im: Image.Image) -> dict[str, Image.Image]:
    """整图 + 三种裁剪。裁剪只动构图，不动主体，用来对齐不同拍摄方式。"""
    w, h = im.size
    out = {"orig": im}
    for name, ratio in (("c85", 0.85), ("c70", 0.70), ("c55", 0.55)):
        cw, ch = int(w * ratio), int(h * ratio)
        # 主体中心略偏上：文胸主图的上半部分通常是产品主体，下半部分常是水印/尺码表
        cx, cy = w // 2, int(h * 0.45)
        left = max(0, min(w - cw, cx - cw // 2))
        top = max(0, min(h - ch, cy - ch // 2))
        out[name] = im.crop((left, top, left + cw, top + ch))
    return out


def files_of(spec) -> list[Path]:
    if isinstance(spec, list):
        return [CAL / f for f in spec]
    txt = str(spec)
    if "…" not in txt:
        return []
    a, b = txt.split("…")
    na = int("".join(c for c in a if c.isdigit()))
    nb = int("".join(c for c in b if c.isdigit()))
    ext = Path(b).suffix or ".jpg"
    return [CAL / f"cal_{i:02d}{ext}" for i in range(na, nb + 1)]


def load_groups() -> dict[str, dict]:
    labels = json.loads((CAL / "labels.json").read_text(encoding="utf-8"))
    out = {}
    for g, meta in labels["groups"].items():
        fs = [p for p in files_of(meta.get("files")) if p.exists()]
        if len(fs) >= 2:
            out[g] = {"truth": meta["truth"], "files": fs}
    return out


def main():
    groups = load_groups()
    print(f"可用组 {len(groups)}：{', '.join(sorted(groups))}")

    enc = Encoder()
    MODES = ["orig", "c85", "c70", "c55"]

    # 每个视角单独一套编码：V[mode][组] = (n, 512)
    V: dict[str, dict[str, np.ndarray]] = {m: {} for m in MODES}
    for g, meta in sorted(groups.items()):
        imgs = [Image.open(p).convert("RGB") for p in meta["files"]]
        for m in MODES:
            batch = [views(im)[m] for im in imgs]
            V[m][g] = enc.encode(batch)
        print(f"  编码 {g}: {len(imgs)} 张 × {len(MODES)} 视角（{meta['truth']}）")

    def pair_score(a: str, b: str, ga: str, gb: str, combine: str) -> np.ndarray:
        """两组图两两之间的分数矩阵。combine=max 时跨视角取最大。"""
        if combine == "single":
            return V["orig"][ga] @ V["orig"][gb].T
        best = None
        for m in MODES:
            s = V[m][ga] @ V["orig"][gb].T
            best = s if best is None else np.maximum(best, s)
            s2 = V["orig"][ga] @ V[m][gb].T
            best = np.maximum(best, s2)
            s3 = V[m][ga] @ V[m][gb].T
            best = np.maximum(best, s3)
        return best

    def collect(combine: str):
        pos, neg = [], []
        ks = sorted(groups)
        for g in ks:
            v = V["orig"][g]
            sims = [float(v[i] @ v[j]) for i, j in combinations(range(len(v)), 2)]
            (pos if groups[g]["truth"] == "同款" else neg).extend(sims)
        for i, ga in enumerate(ks):
            for gb in ks[i + 1:]:
                s = pair_score("", "", ga, gb, combine)
                neg.extend(s.ravel().tolist())
        return np.array(pos), np.array(neg)

    print("\n" + "=" * 62)
    print(f"{'方案':<22}{'同款均值':>9}{'同款P5':>9}{'同款最小':>9}{'负例P99':>9}")
    print("=" * 62)

    results = {}
    for combine, label in (("single", "单视角（现状）"), ("max", "多视角取max")):
        pos, neg = collect(combine)
        results[combine] = (pos, neg)
        print(f"{label:<22}{pos.mean():>9.4f}{np.percentile(pos,5):>9.4f}"
              f"{pos.min():>9.4f}{np.percentile(neg,99):>9.4f}")

    print("\n" + "=" * 62)
    print("阈值扫描（正例=组内同款对，负例=全部跨组对）")
    print("=" * 62)
    print(f"{'阈值':>6}{'单视角召回':>12}{'单视角误报':>12}{'多视角召回':>12}{'多视角误报':>12}")
    for t in [0.80, 0.84, 0.86, 0.88, 0.90]:
        p1, n1 = results["single"]
        p2, n2 = results["max"]
        print(f"{t:>6.2f}{(p1>=t).mean():>11.1%}{(n1>=t).mean():>12.2%}"
              f"{(p2>=t).mean():>12.1%}{(n2>=t).mean():>12.2%}")

    p1, n1 = results["single"]
    p2, n2 = results["max"]
    gain_p5 = np.percentile(p2, 5) - np.percentile(p1, 5)
    gain_neg = np.percentile(n2, 99) - np.percentile(n1, 99)
    print("\n" + "=" * 62)
    print(f"同款 P5 提升 {gain_p5:+.4f}，负例 P99 提升 {gain_neg:+.4f}")
    print(f"净收益（同款下限抬升 − 负例上限抬升）= {gain_p5 - gain_neg:+.4f}")
    if gain_p5 - gain_neg > 0.02:
        print("结论：多视角有净收益，值得重建索引。")
    elif gain_p5 - gain_neg > 0:
        print("结论：有微弱净收益，但要权衡 3 倍存储和编码时间。")
    else:
        print("结论：没有净收益，多视角解决不了这个问题，别改架构。")

    (ROOT / "calibration" / "multiview_report.json").write_text(json.dumps({
        "single": {"pos_p5": float(np.percentile(p1, 5)), "neg_p99": float(np.percentile(n1, 99)),
                   "pos_min": float(p1.min()), "pos_mean": float(p1.mean())},
        "multi": {"pos_p5": float(np.percentile(p2, 5)), "neg_p99": float(np.percentile(n2, 99)),
                  "pos_min": float(p2.min()), "pos_mean": float(p2.mean())},
        "modes": MODES,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 calibration/multiview_report.json")


if __name__ == "__main__":
    main()

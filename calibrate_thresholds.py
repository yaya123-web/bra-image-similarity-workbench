"""阈值校准：用人工确认过的 15 组标定集，检查 same/similar 阈值是否站得住。

只读本地图片，不改索引、不改库。
用法：
    set HF_ENDPOINT=https://hf-mirror.com
    .venv\\Scripts\\python.exe calibrate_thresholds.py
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

from build_index import Encoder  # noqa: E402  复用同一套编码，避免两套逻辑打架


def files_of(spec) -> list[Path]:
    """把 labels.json 里的 files 字段解析成实际文件路径。"""
    if isinstance(spec, list):
        return [CAL / f for f in spec]
    # 形如 "cal_09.jpg…cal_16.jpg" 的区间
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
        if len(fs) < 2:
            print(f"  [跳过] {g}：可用图 {len(fs)} 张")
            continue
        out[g] = {"truth": meta["truth"], "files": fs}
    return out


def main():
    groups = load_groups()
    print(f"可用组 {len(groups)}：{', '.join(sorted(groups))}")

    enc = Encoder()

    # 每张图编码一次，组内复用
    vecs: dict[str, np.ndarray] = {}
    for g, meta in groups.items():
        imgs = [Image.open(p).convert("RGB") for p in meta["files"]]
        v = enc.encode(imgs)
        vecs[g] = v
        print(f"  编码 {g}: {len(imgs)} 张（{meta['truth']}）")

    # 1) 组内两两：正例=同款，负例=不同款
    print("\n== 组内两两相似度 ==")
    print(f"{'组':<4}{'真值':<10}{'对数':>4}{'均值':>8}{'最小':>8}{'最大':>8}")
    pos_all, neg_all = [], []
    for g in sorted(groups):
        v = vecs[g]
        idx = range(len(v))
        sims = [float(v[i] @ v[j]) for i, j in combinations(idx, 2)]
        if not sims:
            continue
        pos_all += sims if groups[g]["truth"] == "同款" else []
        neg_all += sims if groups[g]["truth"] != "同款" else []
        print(f"{g:<4}{groups[g]['truth']:<10}{len(sims):>4}"
              f"{np.mean(sims):>8.4f}{min(sims):>8.4f}{max(sims):>8.4f}")

    # 2) 跨组：任意两张不同组的图都视为负例（不同商品）
    print("\n== 跨组（不同组必为不同款）==")
    ks = sorted(groups)
    cross = []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            s = vecs[a] @ vecs[b].T
            cross += s.ravel().tolist()
    cross = np.array(cross)

    pos = np.array(pos_all)
    neg = np.array(neg_all)

    def pct(arr, q):
        return float(np.percentile(arr, q)) if arr.size else float("nan")

    print(f"组内正例  n={pos.size}  均值 {pos.mean():.4f}  P5 {pct(pos,5):.4f} "
          f"最小 {pos.min():.4f}")
    print(f"组内负例  n={neg.size}  均值 {neg.mean():.4f}  P95 {pct(neg,95):.4f} "
          f"最大 {neg.max():.4f}")
    print(f"跨组负例  n={cross.size}  均值 {cross.mean():.4f}  P99 {pct(cross,99):.4f} "
          f"最大 {cross.max():.4f}")

    # 3) 阈值扫描：以组内正例为正样本、组内+跨组负例为负样本
    print("\n== 阈值扫描（正例 = 组内同款对）==")
    allneg = np.concatenate([neg, cross])
    print(f"{'阈值':>6}{'召回':>9}{'误报率':>10}{'精确率':>9}")
    best = None
    for thr in [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94]:
        rec = float((pos >= thr).mean())
        fpr = float((allneg >= thr).mean())
        prec = float(pos[pos >= thr].size / max(1, (pos >= thr).sum() + (allneg >= thr).sum()))
        print(f"{thr:>6.2f}{rec:>9.1%}{fpr:>10.2%}{prec:>9.1%}")
        if 0.70 <= rec <= 0.95:
            best = (thr, rec, fpr, prec)

    print("\n== 结论 ==")
    print(f"组内同款最低分 {pos.min():.4f}，跨组最大分 {cross.max():.4f}")
    overlap = pos.min() < pct(allneg, 99.9)
    if overlap:
        print("正负在 0.90 附近有重叠：纯靠单一阈值无法干净分开，"
              "建议 same 档只做「优先复核」用，不要当结论。")
    if best:
        print(f"若目标是召回 70–95%，建议 same_threshold ≈ {best[0]:.2f}"
              f"（召回 {best[1]:.0%}，误报 {best[2]:.2%}）")

    out = ROOT / "calibration" / "threshold_report.json"
    out.write_text(json.dumps({
        "pos_mean": float(pos.mean()), "pos_min": float(pos.min()), "pos_p5": pct(pos, 5),
        "neg_mean": float(neg.mean()), "neg_max": float(neg.max()), "neg_p95": pct(neg, 95),
        "cross_max": float(cross.max()), "cross_p99": pct(cross, 99),
        "n_pos": int(pos.size), "n_neg": int(allneg.size),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {out}")


if __name__ == "__main__":
    main()

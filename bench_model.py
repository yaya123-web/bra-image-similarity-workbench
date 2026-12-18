# -*- coding: utf-8 -*-
"""对比 chinese-clip ViT-B/16 与 ViT-L/14 在同款判定上的区分度。

只用标定集，不碰业务库。判据：同款 P5 能不能抬起来、负例 P99 会不会跟着涨。
如果净收益不明显，就别花 2 小时重建索引。

用法：
    set HF_ENDPOINT=https://hf-mirror.com
    .venv\\Scripts\\python.exe bench_model.py
    .venv\\Scripts\\python.exe bench_model.py --only large    # 只测大模型
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CAL = ROOT / "calibration"
sys.path.insert(0, str(ROOT))

MODELS = {
    "base": "OFA-Sys/chinese-clip-vit-base-patch16",
    "large": "OFA-Sys/chinese-clip-vit-large-patch14",
}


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


def encode_all(model_name: str, groups: dict) -> dict[str, np.ndarray]:
    import torch
    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    print(f"  加载 {model_name} …", flush=True)
    model = ChineseCLIPModel.from_pretrained(model_name).eval()
    proc = ChineseCLIPProcessor.from_pretrained(model_name)
    dim = model.config.projection_dim
    print(f"  维度 {dim}", flush=True)

    out = {}
    for g, meta in sorted(groups.items()):
        imgs = [Image.open(p).convert("RGB") for p in meta["files"]]
        with torch.no_grad():
            inputs = proc(images=imgs, return_tensors="pt")
            vision = model.vision_model(pixel_values=inputs["pixel_values"])
            feat = model.visual_projection(vision.pooler_output)
            feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
        out[g] = feat.numpy().astype("float32")
        print(f"    {g}: {len(imgs)} 张", flush=True)
    del model
    return out


def evaluate(V: dict[str, np.ndarray], groups: dict) -> dict:
    pos, neg = [], []
    for g in sorted(groups):
        v = V[g]
        sims = [float(v[i] @ v[j]) for i, j in combinations(range(len(v)), 2)]
        (pos if groups[g]["truth"] == "同款" else neg).extend(sims)
    ks = sorted(groups)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            neg.extend((V[a] @ V[b].T).ravel().tolist())
    pos, neg = np.array(pos), np.array(neg)
    return {
        "pos_mean": float(pos.mean()), "pos_p5": float(np.percentile(pos, 5)),
        "pos_min": float(pos.min()),
        "neg_mean": float(neg.mean()), "neg_p99": float(np.percentile(neg, 99)),
        "neg_max": float(neg.max()),
        "gap": float(np.percentile(pos, 5) - np.percentile(neg, 99)),
        "dim": int(V[ks[0]].shape[1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["base", "large"], default=None)
    args = ap.parse_args()

    groups = load_groups()
    print(f"标定集 {len(groups)} 组，共 {sum(len(v['files']) for v in groups.values())} 张图")

    results = {}
    for key, name in MODELS.items():
        if args.only and key != args.only:
            continue
        print(f"\n=== {key}: {name} ===", flush=True)
        try:
            V = encode_all(name, groups)
            results[key] = evaluate(V, groups)
        except Exception as exc:
            print(f"  失败：{type(exc).__name__}: {exc}")
            results[key] = {"error": f"{type(exc).__name__}: {exc}"}

    print("\n" + "=" * 78)
    print(f"{'模型':<10}{'维度':>6}{'同款均值':>10}{'同款P5':>9}{'负例P99':>9}{'净收益':>9}")
    print("=" * 78)
    for k, r in results.items():
        if "error" in r:
            print(f"{k:<10}  失败")
            continue
        print(f"{k:<10}{r['dim']:>6}{r['pos_mean']:>10.4f}{r['pos_p5']:>9.4f}"
              f"{r['neg_p99']:>9.4f}{r['gap']:>9.4f}")

    if all("error" not in r for r in results.values()) and "base" in results and "large" in results:
        b, l = results["base"], results["large"]
        gain = l["pos_p5"] - b["pos_p5"]
        cost = l["neg_p99"] - b["neg_p99"]
        print("\n" + "=" * 78)
        print(f"同款 P5 提升 {gain:+.4f}，负例 P99 变化 {cost:+.4f}，净收益 {gain - cost:+.4f}")
        if gain - cost > 0.03:
            print("结论：大模型有实质提升，值得重建索引。")
        elif gain - cost > 0:
            print("结论：有微弱提升，但要权衡 2 小时重建 + 双倍内存，建议再看几个难例。")
        else:
            print("结论：没有提升，别换模型。")

    (CAL / "model_report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 calibration/model_report.json")


if __name__ == "__main__":
    main()

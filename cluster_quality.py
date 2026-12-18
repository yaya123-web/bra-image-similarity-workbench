# -*- coding: utf-8 -*-
"""款式聚类质量检查：kNN图 → 阈值剪枝 → 连通分量 → medoid复核。

运营 2026-12-11 给的方法。目的不是自动判同款，而是把「视觉上聚成一簇」的款
摆出来，人工抽查前 20 簇就能判断整批归类质量——比逐条看效率高一个量级。

先用现有 DINOv2 向量跑通流程（快），输出：
  - 每簇 medoid（代表图）+ 成员列表 + 尺寸，按 size 降序
  - 一个 HTML 报告，前 20 簇可视化，直接点开抽查

后续可换 C-RADIOv4 CLS+GeM 向量重跑同一脚本对比。
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
INDEX = BASE / "image_index"


def load():
    V = np.load(INDEX / "vectors.npy").astype("float32")
    K = json.loads((INDEX / "keys.json").read_text(encoding="utf-8"))
    # 只聚类我店已上架款（ods）——这些才是"我店有没有同款"的判断对象
    own = np.array([i for i, k in enumerate(K) if k.get("source_type") == "ods"], dtype=np.int64)
    return V[own], [K[i] for i in own]


def cluster(V, K, thr=0.94, knn=8):
    """阈值剪枝的 kNN 图 + 连通分量。"""
    n = len(V)
    # 分块算相似度，避免 O(n²) 内存
    S = np.zeros((n, n), dtype="float32")
    bs = 512
    for s in range(0, n, bs):
        e = min(n, s + bs)
        S[s:e] = V[s:e] @ V.T
    np.fill_diagonal(S, -1)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 互近邻剪枝：A 在 B 的 top-k 且 B 在 A 的 top-k 才连边。
    # 单纯单向 kNN 会有链式效应——文胸同质化下 A~B 0.94、B~C 0.94 但 A、C 不同款，
    # 串成上千条的巨型连通分量（实测阈值0.94时最大簇1869条，完全不可用）。
    topk = np.argsort(-S, axis=1)[:, :knn]
    topk_sets = [set(row.tolist()) for row in topk]
    mutual = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in topk[i]:
            if i in topk_sets[j]:
                mutual[i, j] = mutual[j, i] = True
    edges = 0
    for i in range(n):
        for j in topk[i]:
            if mutual[i, j] and S[i, j] >= thr and i < j:
                union(i, int(j))
                edges += 1

    comps = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)
    return comps, S, edges


def medoids(comp, S):
    """每簇取与其他成员平均相似度最高的作为 medoid。"""
    if len(comp) == 1:
        return comp[0]
    sub = S[np.ix_(comp, comp)]
    cores = sub.sum(axis=1)
    return comp[int(np.argmax(cores))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.94)
    ap.add_argument("--knn", type=int, default=8)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()

    print("加载我店款向量…")
    V, K = load()
    print(f"  {len(V)} 条")
    print(f"聚类 threshold={a.thr} knn={a.knn} …")
    comps, S, edges = cluster(V, K, a.thr, a.knn)
    groups = []
    for root, members in comps.items():
        if len(members) < 2:
            continue
        m = medoids(members, S)
        groups.append({"medoid": m, "size": len(members), "members": members})
    groups.sort(key=lambda g: -g["size"])
    print(f"  连边 {edges}，多成员簇 {len(groups)}，最大簇 {groups[0]['size'] if groups else 0}")

    # 输出 JSON
    out = {"threshold": a.thr, "knn": a.knn, "n_items": len(V),
           "groups": [{"medoid_key": K[g["medoid"]]["source_key"],
                       "medoid_img": K[g["medoid"]]["img_url"],
                       "medoid_title": K[g["medoid"]].get("item_name"),
                       "size": g["size"],
                       "members": [{"key": K[i]["source_key"], "img": K[i]["img_url"],
                                    "title": K[i].get("item_name")} for i in g["members"]]}
                      for g in groups[:200]]}
    (BASE / "calibration" / "cluster_quality.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 输出 HTML 报告（前20簇，每簇 medoid + 成员小图）
    rows = []
    for gi, g in enumerate(groups[:a.top], 1):
        md = K[g["medoid"]]
        cards = []
        for i in g["members"][:12]:
            k = K[i]
            cards.append(f'<div class="c"><img src="{html.escape(k["img_url"] or "")}" loading="lazy">'
                         f'<span>{html.escape(str(k.get("item_name") or "")[:22])}</span></div>')
        rows.append(f'<section><h3>簇 {gi} · {g["size"]} 个成员 · medoid: '
                    f'{html.escape(str(md.get("item_name") or "")[:34])}</h3>'
                    f'<div class="grid">{"".join(cards)}</div></section>')

    doc = """<!doctype html><meta charset="utf-8"><title>款式聚类质量检查</title>
<style>
body{font:14px/1.5 -apple-system,Segoe UI,sans-serif;background:#fafafa;color:#222;margin:24px}
h1{font-size:20px}h3{font-size:14px;margin:18px 0 8px;color:#444}
section{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:12px 14px;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:8px}
.c{text-align:center}.c img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:6px;border:1px solid #eee}
.c span{display:block;font-size:10px;color:#888;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-top:3px}
</style><h1>款式聚类质量检查 · 前 20 簇</h1>
<p>判定口径：DINOv2 相似分 ≥ {thr} 建 kNN 边（k={knn}），连通分量成簇。人工抽查：同簇是否真是同款？</p>
{body}""".replace("{thr}", str(a.thr)).replace("{knn}", str(a.knn)).replace("{body}", "\n".join(rows))
    (BASE / "shots" / "cluster_quality.html").write_text(doc, encoding="utf-8")
    print("已写 calibration/cluster_quality.json 和 shots/cluster_quality.html")


if __name__ == "__main__":
    main()

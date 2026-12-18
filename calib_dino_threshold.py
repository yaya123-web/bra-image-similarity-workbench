# -*- coding: utf-8 -*-
"""在 DINOv2 索引上重定阈值

DINO 的分数尺度和 CLIP 完全不同：
    CLIP 四区   同款中位 0.916 / 不同款中位 0.869（挤在 0.05 区间里）
    DINOv2 整图 同款中位 0.946 / 不同款中位 0.775（拉开 0.17）
所以旧的 0.935 不能直接用。

用运营判过的 21 条扫候选阈值，输出准确率曲线。
"""
from __future__ import annotations

import json
import numpy as np

import sys
sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())
idx = server.load_index()
print(f"索引 {idx['meta'].get('version')}  {idx['vectors'].shape}")
keys = idx["keys"]
pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
V = idx["vectors"]

rows = json.load(open("shots/judged_21.json", encoding="utf-8"))
out = []
for r in rows:
    left, right = r["pk"].split("|")
    t, k = left.split(":", 1)
    i, j = pos.get((t, str(k))), pos.get(("ods", str(right)))
    if i is None or j is None:
        print(f"  索引缺图：{r['pk'][:50]}")
        continue
    s = float(np.dot(V[i], V[j]))
    out.append((r["v"], s))

P = [s for v, s in out if v == "same"]
N = [s for v, s in out if v != "same"]
print(f"\n样本 {len(out)}：同款 {len(P)} / 不同款 {len(N)}")
print(f"同款 min {min(P):.4f} 中位 {np.median(P):.4f}")
print(f"不同款 max {max(N):.4f} 中位 {np.median(N):.4f}")


def auc(p, n):
    a = np.concatenate([p, n])
    o = np.argsort(a)
    rk = np.empty(len(a))
    rk[o] = np.arange(1, len(a) + 1)
    return (rk[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


print(f"AUC {auc(np.array(P), np.array(N)):.4f}\n")

print(f"{'阈值':>7}{'准确率':>9}{'precision':>11}{'recall':>9}{'TP':>4}{'FP':>4}{'FN':>4}")
best = None
for t in np.arange(0.86, 0.99, 0.005):
    tp = sum(1 for s in P if s >= t)
    fp = sum(1 for s in N if s >= t)
    fn = len(P) - tp
    acc = (tp + (len(N) - fp)) / len(out)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / len(P) if P else 0
    if best is None or acc > best[0] or (acc == best[0] and prec > best[1]):
        best = (acc, prec, t, rec, tp, fp, fn)
    if abs(t * 1000 - round(t * 1000)) < 1e-6 and int(round(t * 1000)) % 10 == 0:
        print(f"{t:>7.3f}{acc*100:>8.1f}%{prec*100:>10.1f}%{rec*100:>8.1f}%{tp:>4}{fp:>4}{fn:>4}")

print(f"\n最优阈值 {best[2]:.3f}  准确率 {best[0]*100:.1f}%  "
      f"precision {best[1]*100:.1f}%  recall {best[3]*100:.1f}%")
print(f"（TP {best[4]} / FP {best[5]} / FN {best[6]}，共 {len(out)} 条）")

print("\n逐条：")
for i, (v, s) in enumerate(out, 1):
    print(f"  {i:>2} {v:<5}{s:.4f}")

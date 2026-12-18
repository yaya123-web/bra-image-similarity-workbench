# -*- coding: utf-8 -*-
"""验证：DINOv3 原始特征（不投影）做同款裁判的稳定性 + 阈值标定。

发现：投影反而降 AUC（0.8692→0.8606），因为 DINOv3 的原始 CLS+patch
已经是高质量判别特征，不需要再投影（DINOv2 才需要）。
"""
from __future__ import annotations
import numpy as np, torch, json

z=np.load("calibration/metric_v3_feats/pairs.npz")
A=z["A"].astype("float32"); B=z["B"].astype("float32"); y=z["y"]
s=np.array([float(A[i]@B[i]) for i in range(len(y))])

def auc(sc,lab):
    p=[a for a,l in zip(sc,lab) if l==1];n=[a for a,l in zip(sc,lab) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

print(f"全量 AUC={auc(s,y):.4f}  样本{len(y)} 同款{y.sum()}")
# 多随机划分验证稳定性
for seed in [1,7,42,100,2026]:
    rng=np.random.default_rng(seed);idx=rng.permutation(len(y))
    va=idx[int(len(y)*0.8):]
    print(f"  seed{seed:<5} 留出集 AUC={auc(s[va],y[va]):.4f}")

# 阈值标定（全量）
def met(t):
    pr=s>=t;tp=int((pr&(y==1)).sum());fp=int((pr&(y==0)).sum())
    fn=int((~pr&(y==1)).sum());tn=int((~pr&(y==0)).sum())
    return (tp+tn)/len(y),tp/max(1,tp+fp),tp/max(1,tp+fn)
print("=== 阈值曲线 ===")
best=None
for t in np.arange(0.80,0.99,0.01):
    acc,prec,rec=met(t)
    if best is None or acc>best[1]: best=(t,acc,prec,rec)
for t in [0.88,0.90,0.92,0.94,0.96]:
    a,p,r=met(t);print(f"  t={t:.2f} acc={a:.3f} prec={p:.3f} rec={r:.3f}")
print(f"最优 t={best[0]:.3f} acc={best[1]:.3f} prec={best[2]:.3f} rec={best[3]:.3f}")
json.dump({"threshold":float(best[0]),"auc":float(auc(s,y))},
          open("models/v3_raw_judge.json","w"),indent=2)

# -*- coding: utf-8 -*-
"""公平对撞：当前DINOv2投影裁判 vs 新DINOv3原始裁判。

同一批1063对、同样的多划分、各自在训练集调阈值→留出集评测。
避免"全量标定"和"留出评测"混用造成的口径错觉。
"""
from __future__ import annotations
import numpy as np, torch, json

# 当前系统：DINOv2 投影裁判
z2=np.load("calibration/metric_stable/pairs.npz")
A2=z2["A"].astype("float32");B2=z2["B"].astype("float32");y=z2["y"]
ck=torch.load("models/metric_proj.pt",weights_only=False)
from train_metric import Proj
net2=Proj();net2.load_state_dict(ck["state"]);net2.eval()
with torch.no_grad():
    PA=net2(torch.tensor(A2)).numpy();PB=net2(torch.tensor(B2)).numpy()
s2=np.array([float(PA[i]@PB[i]) for i in range(len(y))])

# 新方案：DINOv3 原始裁判
z3=np.load("calibration/metric_v3_feats/pairs.npz")
A3=z3["A"].astype("float32");B3=z3["B"].astype("float32")
s3=np.array([float(A3[i]@B3[i]) for i in range(len(y))])

def auc(sc,lab):
    p=[a for a,l in zip(sc,lab) if l==1];n=[a for a,l in zip(sc,lab) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

def best_thr(sc,lab):
    best=(0.5,0)
    for t in np.arange(0.70,0.99,0.005):
        pr=sc>=t;tp=int((pr&(lab==1)).sum());fp=int((pr&(lab==0)).sum())
        fn=int((~pr&(lab==1)).sum());tn=int((~pr&(lab==0)).sum())
        acc=(tp+tn)/len(lab)
        if acc>best[1]: best=(float(t),acc)
    return best[0]

print(f"全量 AUC: DINOv2投影 {auc(s2,y):.4f}  DINOv3原始 {auc(s3,y):.4f}")
print("=== 多划分公平对撞（训练集调阈值→留出集评测）===")
for seed in [1,7,42,100,2026]:
    rng=np.random.default_rng(seed);idx=rng.permutation(len(y))
    tr=idx[:int(len(y)*0.8)];va=idx[int(len(y)*0.8):]
    row=[]
    for name,s in [("V2投影",s2),("V3原始",s3)]:
        t=best_thr(s[tr],y[tr])
        pr=s[va]>=t
        tp=int((pr&(y[va]==1)).sum());fp=int((pr&(y[va]==0)).sum())
        fn=int((~pr&(y[va]==1)).sum());tn=int((~pr&(y[va]==0)).sum())
        acc=(tp+tn)/len(va);prec=tp/max(1,tp+fp);rec=tp/max(1,tp+fn)
        row.append(f"{name} t={t:.3f} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f}")
    print(f"  seed{seed:<5} | "+" | ".join(row))

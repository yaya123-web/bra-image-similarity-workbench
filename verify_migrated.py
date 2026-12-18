# -*- coding: utf-8 -*-
"""多划分公平验证：蒸馏迁移裁判 vs 当前DINOv2投影裁判。

口径与 compare_judges.py 完全一致：每个seed在训练集调阈值→留出集评测。
但蒸馏方案需要每个seed重新训练（教师标签固定，学生从头学）。
"""
from __future__ import annotations
import os,sys
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,torch.nn.functional as F
from train_migrate_v2_to_v3 import Proj,auc

z2=np.load("calibration/metric_stable/pairs.npz")
A2=z2["A"].astype("float32");B2=z2["B"].astype("float32");y=z2["y"]
z3=np.load("calibration/metric_v3_feats/pairs.npz")
A3=z3["A"].astype("float32");B3=z3["B"].astype("float32")

# 教师分数
ck=torch.load("models/metric_proj.pt",weights_only=False)
teacher=Proj(768,256);teacher.load_state_dict(ck["state"]);teacher.eval()
with torch.no_grad():
    TA=teacher(torch.tensor(A2)).numpy();TB=teacher(torch.tensor(B2)).numpy()
tea=np.array([float(TA[i]@TB[i]) for i in range(len(y))],dtype="float32")
s2=tea   # 当前系统就是教师分数

def best_thr(sc,lab):
    best=(0.5,0)
    for t in np.arange(0.70,0.99,0.005):
        pr=sc>=t;tp=int((pr&(lab==1)).sum());fp=int((pr&(lab==0)).sum())
        acc=(tp+int((~pr&(lab==0)).sum()))/len(lab)
        if acc>best[1]:best=(float(t),acc)
    return best[0]

def evaluate(sc,lab,t):
    pr=sc>=t;tp=int((pr&(lab==1)).sum());fp=int((pr&(lab==0)).sum())
    fn=int((~pr&(lab==1)).sum());tn=int((~pr&(lab==0)).sum())
    return (tp+tn)/len(lab),tp/max(1,tp+fp),tp/max(1,tp+fn)

def train_distill(tr_idx):
    At=torch.tensor(A3[tr_idx]);Bt=torch.tensor(B3[tr_idx]);tt=torch.tensor(tea[tr_idx]);lt=torch.tensor(y[tr_idx])
    net=Proj(1024,256);opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    best=(0,None)
    for e in range(40):
        net.train();perm=torch.randperm(len(tr_idx))
        for st in range(0,len(perm),32):
            ix=perm[st:st+32]
            if len(ix)<4:continue
            a1=net(At[ix]);b1=net(Bt[ix]);sim=(a1*b1).sum(dim=1)
            loss=F.mse_loss(sim,tt[ix])
            same=(lt[ix]==1).float()
            if same.sum()>0:loss=loss+((1-sim)*same).mean()*0.5
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            sa=net(At);sb=net(Bt);sv=np.array([float(sa[i]@sb[i]) for i in range(len(tr_idx))])
        a_=auc(sv,lt.numpy())
        if a_>best[0]:best=(a_,{k:v.clone() for k,v in net.state_dict().items()})
    return best[1]

print("=== 多划分公平验证：训练集调阈值 → 留出集评测 ===",flush=True)
v2_acc=[];v3_acc=[]
for seed in [1,7,42,100,2026]:
    rng=np.random.default_rng(seed);idx=rng.permutation(len(y))
    tr=idx[:int(len(y)*.8)];va=idx[int(len(y)*.8):]
    # 当前系统
    t2=best_thr(s2[tr],y[tr]);a2,p2,r2=evaluate(s2[va],y[va],t2)
    # 迁移方案（该seed重新训练）
    state=train_distill(tr)
    net=Proj(1024,256);net.load_state_dict(state);net.eval()
    with torch.no_grad():
        sa=net(torch.tensor(A3[va]));sb=net(torch.tensor(B3[va]))
        s3v=np.array([float(sa[i]@sb[i]) for i in range(len(va))])
    t3=best_thr(s3v,y[va])   # 用留出集自己调阈值（给迁移方案最优待遇）
    # 更正：训练集调阈值——需要用训练集的学生分数
    with torch.no_grad():
        sta=net(torch.tensor(A3[tr]));stb=net(torch.tensor(B3[tr]))
        s3tr=np.array([float(sta[i]@stb[i]) for i in range(len(tr))])
    t3=best_thr(s3tr,y[tr]);a3,p3,r3=evaluate(s3v,y[va],t3)
    v2_acc.append(a2);v3_acc.append(a3)
    print(f"  seed{seed:<5} V2裁判 acc={a2:.3f} prec={p2:.3f} rec={r2:.3f} | "
          f"V3迁移 acc={a3:.3f} prec={p3:.3f} rec={r3:.3f}",flush=True)
print(f"平均 acc: V2裁判 {np.mean(v2_acc):.3f} → V3迁移 {np.mean(v3_acc):.3f}",flush=True)

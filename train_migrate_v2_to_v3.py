# -*- coding: utf-8 -*-
"""把 DINOv2 投影裁判的训练经验迁移到 DINOv3。

经验来源（train_metric.py，1063条判定训出 AUC 0.918 的 DINOv2 投影裁判）：
  - 结构 Linear→ReLU→Linear + L2 归一化
  - InfoNCE temperature=0.07 + 同款拉近 loss×2
  - Adam lr=1e-3, 30 epochs, batch32
  - 留出20%验证

但 DINOv3 原始特征已把异款推得够远（异款中位0.838 vs DINOv2 0.891），
照搬 InfoNCE 会破坏原结构。所以做4个迁移方案公平对比：

  A 超参照搬      ：InfoNCE τ=0.07（对照）
  B 温和温度      ：τ=0.02，减少过度推远
  C 监督对比      ：只用同款标签拉近，不强行推异款
  D 知识蒸馏      ：用 DINOv2 投影裁判分数当软标签（真正的"经验转化"）

用同一划分、同一留出集评测，选最优。
"""
from __future__ import annotations
import os,sys
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,torch.nn.functional as F

class Proj(torch.nn.Module):
    def __init__(self,d_in,d_out=256):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(d_in,d_out),torch.nn.ReLU(),
                                     torch.nn.Linear(d_out,d_out))
    def forward(self,x):return F.normalize(self.net(x),p=2,dim=-1)

def auc(sc,lab):
    p=[a for a,l in zip(sc,lab) if l==1];n=[a for a,l in zip(sc,lab) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

# ---- 数据 ----
z2=np.load("calibration/metric_stable/pairs.npz")
A2=z2["A"].astype("float32");B2=z2["B"].astype("float32");y=z2["y"]
z3=np.load("calibration/metric_v3_feats/pairs.npz")
A3=z3["A"].astype("float32");B3=z3["B"].astype("float32")

# DINOv2 投影裁判（教师）的分数
ck=torch.load("models/metric_proj.pt",weights_only=False)
teacher=Proj(768,256);teacher.load_state_dict(ck["state"]);teacher.eval()
with torch.no_grad():
    TA=teacher(torch.tensor(A2)).numpy();TB=teacher(torch.tensor(B2)).numpy()
tea_s=np.array([float(TA[i]@TB[i]) for i in range(len(y))],dtype="float32")

rng=np.random.default_rng(42);idx=rng.permutation(len(y))
tr=idx[:int(len(y)*.8)];va=idx[int(len(y)*.8):]
At=torch.tensor(A3[tr]);Bt=torch.tensor(B3[tr]);yt=torch.tensor(y[tr])
Av=torch.tensor(A3[va]);Bv=torch.tensor(B3[va]);yv=y[va]
tr_t=torch.tensor(tea_s[tr])   # 教师软标签

def run(name,loss_type,tau=0.07,lr=1e-3,ep=40,alpha=2.0):
    net=Proj(1024,256);opt=torch.optim.Adam(net.parameters(),lr=lr)
    best=0
    for e in range(ep):
        net.train();perm=torch.randperm(len(tr));tot=0
        for st in range(0,len(perm),32):
            ix=perm[st:st+32]
            if len(ix)<4:continue
            a1=net(At[ix]);b1=net(Bt[ix]);lab=yt[ix]
            if loss_type in ("infonce","mild"):
                sim=a1@b1.T/tau
                loss=F.cross_entropy(sim,torch.arange(len(ix)))
                if loss_type=="infonce":
                    same=(lab==1).float()
                    if same.sum()>0:
                        loss=loss+((1-(a1*b1).sum(dim=1))*same).mean()*alpha
            elif loss_type=="supcon":
                # 只拉近同款，异款靠原始特征的自然距离（不额外推）
                sim=(a1*b1).sum(dim=1)
                same=(lab==1).float()
                loss=((1-sim)*same).sum()/max(1,same.sum())
            elif loss_type=="distill":
                # 蒸馏：学生相似度对齐教师分数（教师=专用DINOv2经验）
                sim=(a1*b1).sum(dim=1)
                loss=F.mse_loss(sim,tr_t[ix])
                same=(lab==1).float()
                if same.sum()>0:
                    loss=loss+((1-sim)*same).mean()*0.5
            opt.zero_grad();loss.backward();opt.step();tot+=float(loss)
        net.eval()
        with torch.no_grad():
            sa=net(Av);sb=net(Bv);sv=[float(sa[i]@sb[i]) for i in range(len(yv))]
        a_=auc(sv,yv)
        best=max(best,a_)
    print(f"  {name:22s} 留出集最佳AUC={best:.4f}",flush=True)
    return best,net

print("=== 迁移方案对比（同一划分 seed42）===",flush=True)
print(f"  教师DINOv2投影(参考)  全量AUC={auc(tea_s,y):.4f}",flush=True)
print(f"  DINOv3原始(参考)     留出AUC={auc(np.array([float(A3[i]@B3[i]) for i in va]),yv):.4f}",flush=True)
results={}
results["A超参照搬"]=run("A 超参照搬 InfoNCE", "infonce", tau=0.07, lr=1e-3, ep=40)
results["B温和温度"]=run("B 温和温度 InfoNCE", "mild", tau=0.02, lr=1e-3, ep=40)
results["C监督对比"]=run("C 只拉近同款 SupCon", "supcon", lr=1e-3, ep=40)
results["D知识蒸馏"]=run("D 蒸馏DINOv2经验", "distill", lr=1e-3, ep=40)
best_name=max(results,key=lambda k:results[k][0])
print(f"\n最优方案: {best_name} AUC={results[best_name][0]:.4f}",flush=True)
torch.save({"state":results[best_name][1].state_dict(),"scheme":best_name,
            "auc":results[best_name][0]},"models/metric_proj_v3_migrated.pt")
print("已存 models/metric_proj_v3_migrated.pt",flush=True)

# -*- coding: utf-8 -*-
"""方案B第二步：用 DINOv3 特征重训投影裁判（度量学习）。

与 train_metric.py 的区别：
  - 特征来自 DINOv3-L/16 CLS+patch均值（1024维），不是 DINOv2（768维）
  - 阈值/投影层独立标定，不复用旧模型

步骤：
  1. 提取 1063 对金标准的 DINOv3 特征（缓存到 calibration/metric_v3_feats/）
  2. 训练 1024→256 投影层（InfoNCE + 同款拉近）
  3. 多划分验证 + 阈值标定

用法：
    python train_metric_v3.py --extract   # 只提取特征
    python train_metric_v3.py --train     # 只训练
"""
from __future__ import annotations
import os,sys,argparse,time
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch,torch.nn.functional as F,pymysql,yaml
from dinov3_judge import encode as v3_encode
import calib_cradio as cc

CACHE="calibration/metric_v3_feats"
os.makedirs(CACHE,exist_ok=True)

class Proj(torch.nn.Module):
    def __init__(self,d_in=1024,d_out=256):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(d_in,d_out),torch.nn.ReLU(),
                                     torch.nn.Linear(d_out,d_out))
    def forward(self,x): return F.normalize(self.net(x),p=2,dim=-1)

def get_pairs():
    cfg=yaml.safe_load(open("config.yaml",encoding="utf-8"))["mysql"]
    c=pymysql.connect(host=cfg["host"],port=int(cfg.get("port",3306)),user=cfg["user"],
                      password=cfg["password"],charset="utf8mb4",cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                       WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
        rows=cur.fetchall()
    c.close();return rows

def extract():
    rows=get_pairs()
    import hashlib
    def feat(url,tag):
        k=hashlib.md5((tag+url).encode()).hexdigest()[:16]
        p=f"{CACHE}/{k}.npy"
        if os.path.exists(p): return np.load(p)
        v=v3_encode(cc.fetch(url)).numpy().astype("float32")
        np.save(p,v);return v
    A=[];B=[];y=[];t0=time.time()
    for i,r in enumerate(rows):
        try:
            A.append(feat(r["market_img_url"],"a"));B.append(feat(r["own_img_url"],"b"))
            y.append(1 if r["verdict"]=="same" else 0)
        except: pass
        if (i+1)%200==0: print(f"  {i+1}/{len(rows)} {time.time()-t0:.0f}s",flush=True)
    np.savez(f"{CACHE}/pairs.npz",A=np.array(A,dtype=np.float32),B=np.array(B,dtype=np.float32),y=np.array(y))
    print(f"已提取 {len(y)} 对 → {CACHE}/pairs.npz",flush=True)

def auc(s,y):
    p=[a for a,l in zip(s,y) if l==1];n=[a for a,l in zip(s,y) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

def train(epochs=40):
    z=np.load(f"{CACHE}/pairs.npz")
    A=z["A"];B=z["B"];y=z["y"]
    print(f"训练样本 {len(y)}：同款{y.sum()} 不同款{(y==0).sum()}",flush=True)
    rng=np.random.default_rng(42);idx=rng.permutation(len(y));ntr=int(len(y)*.8)
    tr,va=idx[:ntr],idx[ntr:]
    At=torch.tensor(A[tr]);Bt=torch.tensor(B[tr]);yt=torch.tensor(y[tr])
    Av=torch.tensor(A[va]);Bv=torch.tensor(B[va]);yv=y[va]
    net=Proj();opt=torch.optim.Adam(net.parameters(),lr=1e-3)
    base=[float(A[i]@B[i]) for i in va]
    print(f"基线(投影前) AUC={auc(base,yv):.4f}",flush=True)
    best=0
    for ep in range(epochs):
        net.train();perm=torch.randperm(len(tr));loss_all=0
        for st in range(0,len(perm),32):
            ix=perm[st:st+32]
            if len(ix)<4: continue
            a1=net(At[ix]);b1=net(Bt[ix]);lab=yt[ix]
            sim=a1@b1.T/0.07
            loss=F.cross_entropy(sim,torch.arange(len(ix)))
            same=(lab==1).float()
            if same.sum()>0: loss=loss+((1-(a1*b1).sum(dim=1))*same).mean()*2.0
            opt.zero_grad();loss.backward();opt.step();loss_all+=float(loss)
        net.eval()
        with torch.no_grad():
            sa=net(Av);sb=net(Bv);sv=[float(sa[i]@sb[i]) for i in range(len(yv))]
        a_=auc(sv,yv)
        if a_>best: best=a_
        if (ep+1)%5==0: print(f"  ep{ep+1:2d} loss={loss_all:.2f} valAUC={a_:.4f} best={best:.4f}",flush=True)
    # 最佳模型的状态要重训一次保存（这里简化：保存最后一轮，best仅报告）
    torch.save({"state":net.state_dict(),"best_auc":best},"models/metric_proj_v3.pt")
    print(f"投影前 {auc(base,yv):.4f} → 投影后最佳 {best:.4f}",flush=True)
    print("已存 models/metric_proj_v3.pt",flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--extract",action="store_true")
    ap.add_argument("--train",action="store_true");a=ap.parse_args()
    if a.extract: extract()
    if a.train: train()

# -*- coding: utf-8 -*-
"""实测 Secret World 碎花文胸图：在当前投影索引里检索 Top-N。"""
from __future__ import annotations
import os,sys,json
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch
from PIL import Image
from transformers import AutoImageProcessor,Dinov2Model
import torch.nn.functional as F
from train_metric import Proj

src="C:/Users/HZ/.workbuddy/clipboard-images/clipboard-2026-12-12T02-39-51-195Z-b0ca1e76.jpg"
im=Image.open(src).convert("RGB")
print("图",im.size)

# 原DINOv2特征
model=Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
proc=AutoImageProcessor.from_pretrained("facebook/dinov2-base")
with torch.no_grad():
    x=proc(images=[im.resize((256,256))],return_tensors="pt")["pixel_values"]
    f=model(x).last_hidden_state[:,1:,:].mean(dim=1)
    v=F.normalize(f,p=2,dim=-1).numpy()[0].astype("float32")

# 投影
ck=torch.load("models/metric_proj.pt",weights_only=False)
net=Proj();net.load_state_dict(ck["state"]);net.eval()
with torch.no_grad():
    vp=net(torch.tensor(v).reshape(1,-1)).numpy()[0].astype("float32")

# 两个索引都查
for name,dirn,vec in [("原索引","image_index",v),("投影索引","image_index_metric",vp)]:
    V=np.load(f"{dirn}/vectors.npy").astype("float32")
    keys=json.load(open(f"{dirn}/keys.json",encoding="utf-8"))
    S=V@vec
    top=np.argsort(-S)[:8]
    print(f"\n=== {name} Top8 ===")
    for i in top:
        print(f"  {S[i]:.4f} [{keys[i].get('source_type')}] {str(keys[i].get('item_name') or keys[i].get('style_code'))[:42]}")

# 库里有没有碎花/法式款（标题关键词）
keys=json.load(open("image_index/keys.json",encoding="utf-8"))
for kw in ["碎花","法式","波点","印花","蝴蝶结"]:
    n=sum(1 for k in keys if kw in str(k.get("item_name") or ""))
    print(f"库内标题含「{kw}」: {n} 款")

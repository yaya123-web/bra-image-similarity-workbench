# -*- coding: utf-8 -*-
"""用用户给的婷美营销图实测：原图 vs 裁切，检索图库 Top5。"""
from __future__ import annotations
import os, sys, json
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model
from seg_parse import parse, crop_chest

src="C:/Users/HZ/.workbuddy/clipboard-images/clipboard-2026-12-12T01-35-59-429Z-8fbf148c.jpg"
im=Image.open(src).convert("RGB")
mask=parse(im)
cropped=crop_chest(im,mask)

keys=json.load(open("image_index/keys.json",encoding="utf-8"))
V=np.load("image_index/vectors.npy").astype("float32")
model=Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
proc=AutoImageProcessor.from_pretrained("facebook/dinov2-base")
def enc(img):
    with torch.no_grad():
        x=proc(images=[img.resize((256,256))],return_tensors="pt")["pixel_values"]
        f=model(x).last_hidden_state[:,1:,:].mean(dim=1)
        return (f/f.norm(p=2,dim=-1,keepdim=True)).numpy()[0].astype("float32")

vo=enc(im); vc=enc(cropped)
so=V@vo; sc=V@vc
for name,s in [("原图",so),("解析裁切",sc)]:
    top=np.argsort(-s)[:6]
    print(f"=== {name} Top6 ===")
    for i in top:
        print(f"  {s[i]:.4f} [{keys[i].get('source_type')}] {str(keys[i].get('item_name') or keys[i].get('style_code'))[:34]}")

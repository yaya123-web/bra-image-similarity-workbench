# -*- coding: utf-8 -*-
"""DINOv3 CPU多线程标定：找最快线程数（文档7.6节方法）。"""
from __future__ import annotations
import os,sys,time
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import torch
from transformers import AutoModel,AutoImageProcessor
import calib_cradio as cc

V3="C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
proc=AutoImageProcessor.from_pretrained(V3)
from PIL import Image
im=Image.open("calibration/pool_filter_cache/1000208366375791189.jpg").convert("RGB")
for n in [1,2,4,6,8,12]:
    torch.set_num_threads(n)
    model=AutoModel.from_pretrained(V3).eval()
    x=proc(images=[im],return_tensors="pt")["pixel_values"]
    t0=time.time()
    with torch.no_grad():
        for _ in range(3): model(pixel_values=x)
    dt=(time.time()-t0)/3
    print(f"线程{n}: {dt:.3f}s/张 → 全库 {dt*19119/60:.0f}分钟",flush=True)
    del model

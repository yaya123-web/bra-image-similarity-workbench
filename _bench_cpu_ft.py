# -*- coding: utf-8 -*-
"""量一下本地 CPU 继续训练的速度/内存（最后 k 层可训练）。"""
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from transformers import AutoModel

MODEL_PATH = r"C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

t0 = time.time()
model = AutoModel.from_pretrained(MODEL_PATH).eval()
print("load model %.0fs" % (time.time() - t0), flush=True)
for p in model.parameters():
    p.requires_grad = False
layers = getattr(model, "layer", None)
if layers is None:
    layers = model.model.layer
K = 6
for blk in layers[-K:]:
    for p in blk.parameters():
        p.requires_grad = True
for p in model.norm.parameters():
    p.requires_grad = True
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable %.1fM" % (n_tr / 1e6), flush=True)

bs = 8
x = torch.randn(bs, 3, 224, 224)
t0 = time.time()
out = model(pixel_values=x)
h = out.last_hidden_state
feat = h[:, 0, :] + h[:, 1 + 4:, :].mean(dim=1)
loss = (feat ** 2).mean()
loss.backward()
print("fwd+bwd batch %d: %.1fs" % (bs, time.time() - t0), flush=True)

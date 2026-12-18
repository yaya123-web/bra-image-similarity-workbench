# -*- coding: utf-8 -*-
"""DINOv3 实时裁判：只对 Top1 候选对编码，不重建全库。

设计（2026-12-12）
-----------------
双轨制现状：
  - 找相似/分档：DINOv2 全库索引（不变，0.8s）
  - 判同款：投影裁判（预计算 19119×256，秒级）

DINOv3 更强（AUC 0.8528 vs 0.8074），但全库重建要 144 分钟。
本模块走「实时裁判」路线：只对本次扫描的 Top1 候选对实时编码，
每批 402 对 × 0.45s ≈ 3 分钟，避免重建全库。

用 CLS+patch 均值（DINOv3 最佳配置，含 register token 处理）。
"""
from __future__ import annotations
import os, sys, torch, io, urllib.parse, urllib.request
from PIL import Image
from transformers import AutoModel, AutoImageProcessor

V3 = "C:/Users/HZ/.cache/modelscope/models/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master"
_model = _proc = None
THRESHOLD = 0.90   # 待金标准标定


def get_model():
    global _model, _proc
    if _model is None:
        torch.set_num_threads(8)   # 8线程最快（标定：144分钟/全库）
        _model = AutoModel.from_pretrained(V3).eval()
        _proc = AutoImageProcessor.from_pretrained(V3)
    return _model, _proc


def encode(im: Image.Image):
    m, p = get_model()
    with torch.no_grad():
        x = p(images=[im.convert("RGB")], return_tensors="pt")["pixel_values"]
        out = m(pixel_values=x).last_hidden_state[0]
        feat = out[0] + out[5:].mean(dim=0)   # CLS + patch均值，跳过4个register
        return feat / feat.norm(p=2, dim=-1, keepdim=True)


def same_score(im_a: Image.Image, im_b: Image.Image) -> float:
    return float(encode(im_a) @ encode(im_b))

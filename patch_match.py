# -*- coding: utf-8 -*-
"""patch 局部匹配 + 与全局分的融合（生产侧小模块）。

背景：2026-12-15 的离线评测（probe_p0.py，400 对人工判定）显示：
    global（DINOv3 整图）  AUC 0.822
    patch（双向最近邻命中率）AUC 0.824
    LR 融合（5 折 OOF）     AUC 0.829  ← 系数 patch:global ≈ 2.5:1
    （跨拍摄形态层：global 0.596 / patch 0.699 —— patch 主要赢在跨形态）
所以把 global+patch 的逻辑回归融合接到「同款校准 · 找同款」的候选里，
按融合分排序；失败/缺图时退回全局分，不影响原流程。
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
MODEL_DIR = str(BASE / "image_index_dinov3")
_PARAMS = BASE / "patch_fusion.json"

_ENC = {"m": None}
_TOK_CACHE: dict[str, np.ndarray] = {}


def _params() -> dict:
    try:
        return json.loads(_PARAMS.read_text(encoding="utf-8"))
    except Exception:
        # 兜底：离线拟合出来的值是这两个
        return {"mean": [0.9035, 0.4808], "scale": [0.0709, 0.1343],
                "coef": [0.514, 1.297], "intercept": 0.0093}


def _encoder():
    if _ENC["m"] is not None:
        return _ENC["m"]
    from build_index_dinov3 import DinoV3Encoder, N_REGISTER
    enc = DinoV3Encoder("cpu", 8)
    _ENC.update({"m": (enc, N_REGISTER)})
    return _ENC["m"]


def tokens(im: Image.Image) -> np.ndarray:
    """(196, 1024) patch token，已 L2 归一化。"""
    enc, nreg = _encoder()
    import torch
    with torch.no_grad():
        x = enc.proc(images=[im], return_tensors="pt")["pixel_values"]
        h = enc.model(pixel_values=x).last_hidden_state
        p = h[:, 1 + nreg:, :][0]
        p = p / p.norm(p=2, dim=-1, keepdim=True)
    return p.cpu().numpy().astype("float32")


def tokens_from_bytes(data: bytes) -> np.ndarray | None:
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
        return tokens(im)
    except Exception:
        return None


def mutual_ratio(ta: np.ndarray, tb: np.ndarray) -> float:
    s = ta @ tb.T
    ab = s.argmax(axis=1)
    ba = s.argmax(axis=0)
    return float((ba[ab] == np.arange(tb.shape[0])).mean())


def fuse(g: float, p: float) -> float:
    """global + patch 逻辑回归融合概率。"""
    prm = _params()
    m, sc = prm["mean"], prm["scale"]
    c, b = prm["coef"], prm["intercept"]
    z = 0.0
    for v, mm, ss, cc in ((g, m[0], sc[0], c[0]), (p, m[1], sc[1], c[1])):
        z += cc * (v - mm) / ss
    z += b
    return float(1.0 / (1.0 + np.exp(-z)))


def fetch_image(url: str) -> bytes | None:
    url = (url or "").strip()
    if not url:
        return None
    try:
        from urllib.parse import quote
        import urllib.request
        if url.startswith("//"):
            url = "https:" + url
        if "img.alicdn.com" in url or "taobao" in url:
            headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.taobao.com/"}
        else:
            headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(quote(url, safe=":/?&=%#+@!$'()*,;~"), headers=headers)
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read()
    except Exception:
        return None

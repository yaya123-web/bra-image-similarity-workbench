# -*- coding: utf-8 -*-
"""C-RADIOv4 精排：对 DINOv2 粗排出的 (市场款, 我店Top1) 对重新打分。

为什么是精排而不是全量索引
--------------------------
本机纯 CPU，C-RADIOv4(431M) 全量 19k 条编码要 90-180 分钟，不可接受。
粗排+精排：DINOv2 索引(现有)先从全库找 Top1，C-RADIOv4 只对这 Top1 对精排。
每条市场款只编码 2 张图，约 1100 对 ≈ 5-15 分钟，且带磁盘缓存，二次扫描秒级。

融合口径（金标准对撞确定）
--------------------------
summary(2304) = [SigLIP2语义 1152 | DINOv3视觉 1152]
各 L2 后：v = concat(0.25*sig, 0.75*vis)，点积即融合分。
综合 AUC 0.894 vs DINOv2 0.849（70条新样本+21条独立交叉验证）。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, CLIPImageProcessor

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models" / "C-RADIOv4-SO400M"
IMG_CACHE = BASE / "image_index" / "rerank_img_cache"
SCORE_CACHE = BASE / "image_index" / "rerank_score_cache.json"
IMG_CACHE.mkdir(parents=True, exist_ok=True)

ALPHA_SEM = 0.25
BETA_VIS = 0.75


class RadioReranker:
    _inst = None

    def __init__(self):
        self.model = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True).eval()
        self.proc = CLIPImageProcessor.from_pretrained(str(MODEL_DIR))
        self.cache = json.loads(SCORE_CACHE.read_text(encoding="utf-8")) if SCORE_CACHE.exists() else {}

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def _fetch(self, url) -> Image.Image:
        u = urllib.parse.quote(str(url).strip(), safe=":/?&=%#+@!$'()*,;~")
        key = hashlib.md5(u.encode()).hexdigest() + ".jpg"
        p = IMG_CACHE / key
        if p.exists():
            return Image.open(p).convert("RGB")
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        # 必须与校准脚本(calib_cradio_v2.py)一致用 512px —— C-RADIOv4 分辨率敏感，
        # 256px 的分数尺度完全不同，会导致 0.94 阈值失效。
        im.thumbnail((512, 512), Image.LANCZOS)
        im.save(p, quality=88)
        return im

    def _encode(self, images):
        """与 calib_cradio_v2.py 的 α=0.25 融合口径完全一致：
        v = norm( 0.25*norm(SIG) + 0.75*norm(DINO) )  → 1152 维。
        注意：不是把两路拼接成 2304 维，那是另一种口径，分数尺度不同、阈值不能通用。
        """
        with torch.no_grad():
            x = self.proc(images=images, return_tensors="pt", do_resize=True)["pixel_values"]
            summary = self.model(x)[0]                       # (B,2304)
        sig = F.normalize(summary[:, :1152], p=2, dim=-1)
        vis = F.normalize(summary[:, 1152:], p=2, dim=-1)
        fused = ALPHA_SEM * sig + BETA_VIS * vis
        return F.normalize(fused, p=2, dim=-1)               # (B,1152)

    def score_pairs(self, pairs, batch=16):
        """pairs: [(market_url, own_url), ...] → [融合分, ...]，带缓存。"""
        pending, idx_map = [], {}
        out = [None] * len(pairs)
        for i, (a, b) in enumerate(pairs):
            if not a or not b:
                out[i] = 0.0
                continue
            key = hashlib.md5(f"{a}||{b}".encode()).hexdigest()
            if key in self.cache:
                out[i] = float(self.cache[key])
                continue
            idx_map.setdefault(key, []).append(i)
            pending.append((key, a, b))

        if pending:
            # 并发下载（串行下载 2000+ 张图要十几分钟，并发后 1-2 分钟）
            from concurrent.futures import ThreadPoolExecutor, as_completed
            imgs = []
            with ThreadPoolExecutor(max_workers=16) as ex:
                futs = {ex.submit(self._fetch, a): (key, "a") for key, a, b in pending}
                futs.update({ex.submit(self._fetch, b): (key, "b") for key, a, b in pending})
                fetched = {}
                for f in as_completed(futs):
                    key, side = futs[f]
                    try:
                        fetched[(key, side)] = f.result()
                    except Exception:
                        fetched[(key, side)] = None
            for key, a, b in pending:
                ia, ib = fetched.get((key, "a")), fetched.get((key, "b"))
                imgs.append((key, ia, ib))
            valid = [x for x in imgs if x[1] is not None and x[2] is not None]
            for s in range(0, len(valid), batch):
                chunk = valid[s:s + batch]
                va = self._encode([x[1] for x in chunk])
                vb = self._encode([x[2] for x in chunk])
                for j, (key, _, _) in enumerate(chunk):
                    v = float((va[j] * vb[j]).sum())
                    self.cache[key] = round(v, 4)
                    for i in idx_map.get(key, []):
                        out[i] = round(v, 4)
            for key, _, _ in imgs:
                if key in idx_map and self.cache.get(key) is None:
                    for i in idx_map[key]:
                        out[i] = 0.0
            SCORE_CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        return [float(x or 0.0) for x in out]

    def save(self):
        SCORE_CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

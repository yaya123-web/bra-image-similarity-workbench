# -*- coding: utf-8 -*-
"""双轨制同款裁判：用度量学习投影分数判「是不是同款」。

背景（2026-12-12）
------------------
投影索引 AUC 0.91 优于原 DINOv2 0.81，但它压缩了「相似带」——
原空间 0.82 的"有点像"投影后变 0.66，导致「找相似款」丢失。
所以分档/找相似仍用原索引，只在判同款时请投影当裁判。

用法
----
    from metric_judge import same_score
    s = same_score(i, j)   # 两个全局 key 位置 → 投影后的同款分(0~1)或 None
"""
from __future__ import annotations
import os
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
PV = None
THRESHOLD = 0.925


def load():
    global PV
    if PV is not None:
        return PV
    p = os.path.join(BASE, "image_index_metric", "vectors.npy")
    if not os.path.exists(p):
        return None
    try:
        PV = np.load(p).astype("float32")
        return PV
    except Exception:
        return None


def same_score(i: int, j: int) -> float | None:
    V = load()
    if V is None or i >= len(V) or j >= len(V):
        return None
    return float(V[i] @ V[j])


def is_same(i: int, j: int) -> bool | None:
    s = same_score(i, j)
    return None if s is None else (s >= THRESHOLD)

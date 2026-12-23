# -*- coding: utf-8 -*-
"""聚水潭分级候选池：优先 MR 清晰款，低分时才纳入低质图兜底。

为什么：小样本验证（calib_pool_filter.py，60条）显示，限定到 MR 清晰款(834)后
Top1-Top2 分差中位从 0.0000 → 0.0060，差<0.01 占比 82%→67%——模型终于分得清
哪个候选最像。但只留清晰款会漏掉非 MR / 小图款，所以做分级：
  - 优先池：MR 清晰款（834），Top1 分 >= fallback_thr 时直接用
  - 兜底：优先池 Top1 太低（说明优先池里没有）时，把其余候选一起比
不改模型、不改阈值，只换候选池。名单在当前索引目录下的 jst_clear_pool.json。
"""
from __future__ import annotations
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
def _active_pool():
    name = os.environ.get("WB_INDEX", "").strip()
    if not name:
        try:
            name = (BASE / "active_index.txt").read_text(encoding="utf8").strip()
        except OSError:
            pass
    return BASE / (name or "image_index_dinov3") / "jst_clear_pool.json"


POOL_FILE = _active_pool()


def load_pools(jst_idx, keys):
    """返回 (clear_idx, fallback_idx)。clear 是 jst_idx 里 MR 清晰款的子集。"""
    if not POOL_FILE.exists():
        return jst_idx, None  # 名单缺失，退回全部
    try:
        meta = json.load(open(POOL_FILE, encoding="utf-8"))
        clear_set = set(meta.get("clear_idx") or [])
        clear = np_array([i for i in jst_idx if i in clear_set])
        if len(clear) == 0:
            return jst_idx, None
        # 兜底 = 全部 - 清晰
        fallback = np_array([i for i in jst_idx if i not in clear_set])
        return clear, (fallback if len(fallback) else None)
    except Exception:
        return jst_idx, None


def np_array(lst):
    import numpy as np
    return np.array(lst, dtype=np.int64)

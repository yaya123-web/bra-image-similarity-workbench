# -*- coding: utf-8 -*-
"""同款判定经验模型：用人工校准数据训练的逻辑回归。

设计原则
--------
1. 模型只是「加权器」，不是黑盒替身：输入 DINOv2 相似分 + 标题相似度，
   输出「是不是同款」的概率。视觉细节仍由 DINOv2 负责，模型只学「多少分算同款、
   标题像到什么程度能补分」——这正是运营 827 次判定总结出的经验。
2. 可随时回滚：加载失败或配置关闭，自动退回纯阈值 0.94。
3. 重新训练：python train_same_classifier.py（判定样本增加后重跑即可，模型自更新）。

用法
----
    from same_predict import same_prob, model_info
    p = same_prob(dino_score, title_dice)   # None 表示模型不可用
"""
from __future__ import annotations
import pickle
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "same_classifier.pkl"
_model = None
_info = None


def load():
    global _model, _info
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            pack = pickle.load(f)
        _model = pack["model"]
        _info = {k: pack.get(k) for k in ("trained_n", "baseline", "cv", "features")}
        return _model
    except Exception:
        return None


def same_prob(dino_score, title_dice) -> float | None:
    """返回同款概率 0~1；模型不可用时返回 None。"""
    m = load()
    if m is None or dino_score is None:
        return None
    d = float(title_dice or 0.0)
    s = float(dino_score)
    # 必须与 train_same_classifier.py 的 build_features 顺序一致：
    # score, title_dice, title_high, score_x_dice, score_sq
    X = [[s, d, 1.0 if d >= 0.5 else 0.0, s * d, s * s]]
    try:
        return float(m.predict_proba(X)[0][1])
    except Exception:
        return None


def model_info() -> dict | None:
    load()
    return _info

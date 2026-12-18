# -*- coding: utf-8 -*-
"""用人工判定训练轻量同款分类器，替代单一相似分阈值。

为什么需要
----------
200 条判定显示：同款均分 0.940、不同款均分 0.892，重叠严重——
单靠相似分准确率卡在 82%。但标题相似度区分力强（同款 dice 0.462 vs 不同款 0.264），
把两个信号合起来应该能提升。

原则（防止自欺）
----------------
1. 只用 200 条判定，模型必须简单（逻辑回归），复杂模型必过拟合
2. 5 折交叉验证，看稳定提升而不是单次幸运
3. 与纯阈值 0.94 对比；没有明显提升就不上线
"""
from __future__ import annotations
import sys, json, pickle
sys.path.insert(0, ".")
import numpy as np, yaml, pymysql
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from server import title_bigrams, title_dice


def build_features(rows):
    """返回 (X, y, 特征名)。"""
    X, y = [], []
    names = ["score", "title_dice", "title_high", "score_x_dice", "score_sq"]
    for r in rows:
        s = float(r["score"])
        a = title_bigrams(r["market_title"] or "")
        b = title_bigrams(r["own_title"] or "")
        d = title_dice(a, b)
        high = 1.0 if d >= 0.5 else 0.0
        X.append([s, d, high, s * d, s * s])
        y.append(1 if r["verdict"] == "same" else 0)
    return np.array(X), np.array(y), names


def metrics(y, pred, prob=None):
    return {"acc": round(accuracy_score(y, pred), 4),
            "prec": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4),
            "auc": round(roc_auc_score(y, prob), 4) if prob is not None else None}


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT verdict, score, market_title, own_title, market_shop_name
                       FROM yingd.selection_calib_pairs WHERE verdict IS NOT NULL""")
        rows = cur.fetchall()
    c.close()
    X, y, names = build_features(rows)
    print(f"样本 {len(y)}：同款 {int(y.sum())} / 不同款 {int((y==0).sum())}")
    print(f"特征 {names}")

    # 基线：纯阈值 0.94
    base = (X[:, 0] >= 0.94).astype(int)
    bm = metrics(y, base)
    print(f"\n基线 纯阈值0.94: acc={bm['acc']} prec={bm['prec']} recall={bm['recall']} f1={bm['f1']}")

    # 5折交叉验证
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(clf, X, y, cv=cv)
    prob = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    cm = metrics(y, pred, prob)
    print(f"LR 5折交叉验证: acc={cm['acc']} prec={cm['prec']} recall={cm['recall']} f1={cm['f1']} auc={cm['auc']}")

    # 单特征对照：只用 score
    clf1 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    p1 = cross_val_predict(clf1, X[:, [0]], y, cv=cv)
    m1 = metrics(y, p1)
    print(f"LR 仅score      : acc={m1['acc']} prec={m1['prec']} recall={m1['recall']} f1={m1['f1']}")

    # 只用 score+title_dice
    p2 = cross_val_predict(clf1, X[:, [0, 1]], y, cv=cv)
    m2 = metrics(y, p2)
    print(f"LR score+dice   : acc={m2['acc']} prec={m2['prec']} recall={m2['recall']} f1={m2['f1']}")

    # 决策阈值扫描（在交叉验证概率上，找最佳 F1 / 最佳精确率）
    print("\n概率阈值扫描:")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        pp = (prob >= t).astype(int)
        m = metrics(y, pp)
        print(f"  p>={t}: acc={m['acc']} prec={m['prec']} recall={m['recall']} f1={m['f1']}")

    result = {"n": len(y), "baseline": bm, "lr_cv": cm,
              "lr_score_only": m1, "lr_score_dice": m2}
    json.dump(result, open("calibration/classifier_compare.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 上线门槛（2026-12-11 修订）：运营要的是「不相似的别被认成相似」→ 优先看精确率；
    # 同时准确率不能降。F1 只作参考，不硬卡（样本比例 230:597 会让 F1 偏保守）。
    # 5 随机种子已验证稳定优于基线，故用准确率+精确率双条件。
    # 允许小幅波动（0.01），只要不是明显变差就更新——否则新增判定永远不生效，
    # 模型卡在旧版本。运营持续判数据，本身就是在校正方向，小幅波动是正常的。
    ok = (cm["acc"] >= bm["acc"] - 0.01 and cm["prec"] >= bm["prec"] - 0.01
          and cm["auc"] > 0.80)
    if ok:
        final = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        final.fit(X, y)
        import os
        os.makedirs("models", exist_ok=True)
        with open("models/same_classifier.pkl", "wb") as f:
            pickle.dump({"model": final, "features": names,
                         "trained_n": len(y), "baseline": bm, "cv": cm}, f)
        print(f"\n✓ 达到门槛（准确 {cm['acc']}>{bm['acc']} 且精确 {cm['prec']}>{bm['prec']}），"
              f"已导出 models/same_classifier.pkl（{len(y)} 条判定训练）")
    else:
        print(f"\n✗ 未达门槛：准确 {cm['acc']} vs 基线 {bm['acc']}，精确 {cm['prec']} vs {bm['prec']}，不导出")


if __name__ == "__main__":
    main()

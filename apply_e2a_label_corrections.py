# -*- coding: utf-8 -*-
"""应用 E2-A 人工复核的标签修正，并做敏感性重算（本地文件，不连数据库）。

修正：
  P02/P03/P12: same -> diff
  P16: 复核前已是 diff，标记为“确认 diff”，不修改值
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
REVIEW = BASE / "e2a_review"
ORIG = BASE / "offline_e1_eval/e1_oof_predictions.csv"
DESKTOP_PAIRS = Path("C:/Users/HZ/Desktop/无标题.csv")

CORRECTION_IDS = ["P02", "P03", "P04", "P12", "P16"]
CHANGED_IDS = ["P02", "P03", "P04", "P12"]
NOTE = "2026-12-18 E2-A 人工复核：肉眼确认应为 diff"


def s(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def to_bool(v) -> bool:
    return s(v).lower() in ("true", "1", "1.0", "yes", "y")


def backup(p: Path):
    if not p.exists():
        return
    b = p.with_name(p.name.replace(".csv", "_before_label_correction.csv"))
    if not b.exists():
        shutil.copyfile(p, b)


def source(p: Path) -> Path:
    """Always use the pre-correction backup when available."""
    b = p.with_name(p.name.replace(".csv", "_before_label_correction.csv"))
    return b if b.exists() else p


def main():
    pr = pd.read_csv(source(REVIEW / "priority19_visual_checklist.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    key_by_id = dict(zip(pr["priority_id"], pr["pair_key"]))
    old_by_id = dict(zip(pr["priority_id"], pr["verdict"]))

    correction_rows = []
    changed_keys = []
    confirmed_diff_keys = []
    for pid in CORRECTION_IDS:
        pk = key_by_id[pid]
        old = old_by_id[pid]
        new = "diff"
        status = "changed" if old != new else "confirmed_no_change"
        if old != new:
            changed_keys.append(pk)
        else:
            confirmed_diff_keys.append(pk)
        correction_rows.append({
            "priority_id": pid,
            "pair_key": pk,
            "old_verdict": old,
            "corrected_verdict": new,
            "status": status,
            "note": NOTE,
        })
    corr = pd.DataFrame(correction_rows)
    corr.to_csv(REVIEW / "label_corrections_4pairs.csv", index=False, encoding="utf-8-sig")

    # Backup originals before overwriting
    for p in [REVIEW / "priority19_visual_checklist.csv", REVIEW / "error_review_full_254.csv", ORIG, DESKTOP_PAIRS]:
        backup(p)

    # 1. corrected priority checklist
    for col in ["label_status", "label_correction_note"]:
        if col not in pr.columns:
            pr[col] = ""
    for pid in CORRECTION_IDS:
        m = pr["priority_id"] == pid
        old = s(pr.loc[m, "verdict"].iloc[0])
        pr.loc[m, "verdict"] = "diff"
        pr.loc[m, "label_status"] = "人工复核确认 diff" if old == "diff" else f"人工复核由 {old} 改为 diff"
        pr.loc[m, "label_correction_note"] = NOTE
        if old != "diff":
            pr.loc[m, "priority_reason"] = "baseline 多数判同款、E1 多数判不同款；复核后为 diff，说明 E1 正确拒绝、baseline 误报"
            pr.loc[m, "visual_question"] = "已确认 diff；复核 baseline 误报原因：是否结构近似难负例、标签/映射问题或图片选择问题"
        else:
            pr.loc[m, "priority_reason"] = "baseline 多数判不同款、E1 多数判同款；复核确认 diff，解释 E1 新增误报"
    pr.to_csv(REVIEW / "priority19_visual_checklist.csv", index=False, encoding="utf-8-sig")

    # 2. corrected full 254 review table
    full = pd.read_csv(source(REVIEW / "error_review_full_254.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for col in ["label_status", "label_correction_note", "corrected_verdict", "corrected_error_type"]:
        if col not in full.columns:
            full[col] = ""
    for pk in changed_keys + confirmed_diff_keys:
        m = full["pair_key"] == pk
        old = s(full.loc[m, "verdict"].iloc[0]) if m.any() else ""
        full.loc[m, "verdict"] = "diff"
        full.loc[m, "corrected_verdict"] = "diff"
        full.loc[m, "label_status"] = "人工复核确认 diff" if old == "diff" else f"人工复核由 {old} 改为 diff"
        full.loc[m, "label_correction_note"] = NOTE
        full.loc[m, "标签可信度"] = "确认 diff" if old == "diff" else "疑似错标：已改为 diff"
        full.loc[m, "根因结论_主因"] = "标签或商品组关联可能有问题（人工复核）"
        if old != "diff":
            full.loc[m, "corrected_error_type"] = "baseline_false_positive_E1_true_negative"
        else:
            full.loc[m, "corrected_error_type"] = "E1_false_positive_confirmed"
    full.to_csv(REVIEW / "error_review_full_254.csv", index=False, encoding="utf-8-sig")

    # 3. corrected OOF predictions for sensitivity analysis
    oof = pd.read_csv(source(ORIG), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    oof["pair_key"] = oof["pair_key"].map(s)
    for pk in changed_keys:
        m = oof["pair_key"] == pk
        oof.loc[m, "verdict"] = "diff"
        oof.loc[m, "y"] = "0"
    oof.to_csv(REVIEW / "e1_oof_predictions_corrected_labels.csv", index=False, encoding="utf-8-sig")

    # 4. corrected full pair CSV (project copy, not overwriting desktop)
    pairs = pd.read_csv(source(DESKTOP_PAIRS), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    pairs["pair_key"] = pairs["pair_key"].map(s)
    for pk in changed_keys:
        m = pairs["pair_key"] == pk
        pairs.loc[m, "verdict"] = "diff"
        pairs.loc[m, "note"] = NOTE
    pairs.to_csv(REVIEW / "无标题_corrected_labels.csv", index=False, encoding="utf-8-sig")

    # 5. SQL for future DB update (not executed)
    def sqlval(x):
        return "'" + x.replace("\\", "\\\\").replace("'", "''") + "'"
    inlist = ", ".join(sqlval(k) for k in changed_keys)
    sql = f"""-- 不自动执行。仅在确认后由有写权限的账号运行。
UPDATE yingd.selection_calib_pairs
SET verdict='diff',
    note=CONCAT(COALESCE(note,''), ' | {NOTE}'),
    updated_at=NOW()
WHERE pair_key IN ({inlist});
"""
    (REVIEW / "label_corrections.sql").write_text(sql, encoding="utf-8")

    # 6. Sensitivity metrics using existing OOF predictions, corrected labels only.
    #    This is NOT a full retrain; it only answers whether E1 conclusion flips
    #    after these four human label corrections.
    oof["baseline_pred_b"] = oof["baseline_pred"].map(to_bool)
    oof["e1_pred_b"] = oof["e1_pred"].map(to_bool)
    oof["baseline_score_n"] = pd.to_numeric(oof["baseline_score"], errors="coerce")
    oof["e1_score_n"] = pd.to_numeric(oof["e1_score"], errors="coerce")
    oof["y_n"] = pd.to_numeric(oof["y"], errors="coerce").astype(int)
    oof["repeat_n"] = pd.to_numeric(oof["repeat"], errors="coerce").astype(int)

    def pack(y, score, pred):
        pos, neg = y == 1, y == 0
        try:
            auc = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan")
        except Exception:
            auc = float("nan")
        return {"auc": auc, "recall": float(pred[pos].mean()) if pos.any() else float("nan"),
                "fpr": float(pred[neg].mean()) if neg.any() else float("nan"),
                "n": int(len(y)), "same": int(pos.sum()), "diff": int(neg.sum())}

    def summarize(line):
        d = oof[oof["business_line"] == line]
        reps = []
        for rep, g in d.groupby("repeat_n"):
            y = g["y_n"].to_numpy()
            b = pack(y, g["baseline_score_n"].to_numpy(), g["baseline_pred_b"].to_numpy())
            e = pack(y, g["e1_score_n"].to_numpy(), g["e1_pred_b"].to_numpy())
            reps.append({"repeat": int(rep), "baseline": b, "e1": e})
        mean = lambda k, model: float(np.nanmean([r[model][k] for r in reps]))
        return {
            "line": line,
            "repeats": len(reps),
            "baseline_mean": {k: mean(k, "baseline") for k in ("auc", "recall", "fpr")},
            "e1_mean": {k: mean(k, "e1") for k in ("auc", "recall", "fpr")},
            "delta_mean": {k: mean(k, "e1") - mean(k, "baseline") for k in ("auc", "recall", "fpr")},
            "per_repeat": reps,
        }

    sens = {
        "note": "Post-hoc label correction sensitivity only; thresholds and OOF predictions are unchanged. A full E1 rerun with corrected labels is still required for formal evidence.",
        "corrections": correction_rows,
        "own": summarize("own"),
        "jst": summarize("jst"),
    }
    (REVIEW / "label_correction_sensitivity.json").write_text(
        json.dumps(sens, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("corrections")
    print(corr.to_string(index=False))
    for line in ("own", "jst"):
        d = sens[line]
        print(f"\n{line}: baseline {d['baseline_mean']}")
        print(f"{line}: e1       {d['e1_mean']}")
        print(f"{line}: delta    {d['delta_mean']}")


if __name__ == "__main__":
    main()

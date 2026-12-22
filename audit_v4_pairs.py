#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline, read-only audit of labeled pairs against the active DINOv3 v4 index.

This script never connects to MySQL and never modifies the source index. It reads:
  * labeled-pair CSV exported from yingd.selection_calib_pairs
  * optional ODS/JST identity-map CSVs
  * image_index_dinov3_ft_v4 (meta/keys/vectors/color/texture/jst_multi)

It writes all results to a separate output directory.

Recommended invocation (Windows PowerShell, from project root):
  python audit_v4_pairs.py `
    --pairs "calib_pairs_full.csv" `
    --ods-map "sql1.csv" `
    --jst-map "sql2.csv" `
    --index-dir "image_index_dinov3_ft_v4" `
    --out-dir "offline_v4_audit" `
    --verify-n 40 `
    --fetch-multi-color

Dependencies: numpy, pandas, scikit-learn, Pillow; opencv-python is required
for color re-computation. Network access is used only when --verify-n > 0 or
--fetch-multi-color is specified. No credentials are read or required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


# ---------- generic helpers ----------

def read_csv(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
        except Exception as exc:
            last = exc
    raise RuntimeError(f"Cannot read CSV {path}: {last}")


def sstr(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def clean_url(url: str) -> str:
    u = sstr(url)
    if u.startswith("//"):
        u = "https:" + u
    return u


def url_node(url: str) -> str:
    # Exact URL identity, not visual identity; image hashes are not available here.
    return "url:" + hashlib.sha1(clean_url(url).encode("utf-8")).hexdigest()


def parse_pair_key(pair_key: str) -> tuple[str, str, str]:
    """Return market_type, market_key, right_token from '<type>:<key>|<right>'."""
    p = sstr(pair_key)
    if "|" not in p:
        raise ValueError(f"Malformed pair_key: {p}")
    left, right = p.split("|", 1)
    if ":" not in left:
        raise ValueError(f"Malformed left pair token: {left}")
    st, sk = left.split(":", 1)
    return st.strip(), sk.strip(), right.strip()


def parse_right(right: str) -> tuple[str, str]:
    if ":" in right:
        t, k = right.split(":", 1)
        return t.strip(), k.strip()
    return "ods", right.strip()


def l2dot(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("nan")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("nan")
    if np.linalg.norm(a) <= 0 or np.linalg.norm(b) <= 0:
        return float("nan")
    return float(np.dot(a.astype(np.float32), b.astype(np.float32)))


def hist_intersection(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return float("nan")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("nan")
    if float(np.abs(a).sum()) <= 0 or float(np.abs(b).sum()) <= 0:
        return float("nan")
    # LBP histograms are probability histograms, not L2-normalized vectors.
    return float(np.minimum(a.astype(np.float32), b.astype(np.float32)).sum())


class UnionFind:
    def __init__(self):
        self.p: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str):
        if x not in self.p:
            self.p[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        self.add(x)
        if self.p[x] != x:
            self.p[x] = self.find(self.p[x])
        return self.p[x]

    def union(self, a: str, b: str):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def item_node(source_type: str, source_key: str) -> str:
    return f"item:{source_type}:{source_key}"


# ---------- image feature re-computation for integrity checks / multi HSV ----------

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
    "Referer": "https://www.taobao.com/",
}


def fetch_bytes(url: str, timeout: int = 18) -> bytes | None:
    u = clean_url(url)
    if not u:
        return None
    try:
        req = urllib.request.Request(quote(u, safe=":/?&=%#+@!$'()*,;~"), headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def hsv18_from_bytes(data: bytes) -> np.ndarray | None:
    """Exact v3 color recipe from build_color_v3.py (18 dims, L2 normalized)."""
    try:
        import cv2
        arr = np.frombuffer(data, np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            return None
        h, w = im.shape[:2]
        y1, y2 = int(h * 0.1), max(int(h * 0.9), int(h * 0.1) + 1)
        x1, x2 = int(w * 0.1), max(int(w * 0.9), int(w * 0.1) + 1)
        im = im[y1:y2, x1:x2]
        im = cv2.resize(im, (96, 96))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
        H, Sat, Val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        mask = (Sat > 50) & (Val > 40)
        if mask.sum() == 0:
            return None
        hh = np.histogram(H[mask], bins=12, range=(0, 180), weights=Sat[mask])[0]
        hh = hh / (hh.sum() + 1e-6)
        ss = np.histogram(Sat[mask], bins=3, range=(0, 256))[0]
        ss = ss / (ss.sum() + 1e-6)
        gray = float((~mask).mean())
        feat = np.concatenate([hh, ss, [gray, float(mask.mean()), float(Val.mean() / 255.0)]]).astype("float32")
        return feat / (np.linalg.norm(feat) + 1e-6)
    except Exception:
        return None


def _prepare_texture_image(data: bytes) -> Image.Image:
    im = Image.open(__import__("io").BytesIO(data)).convert("RGB")
    g = im.convert("L")
    w, h = g.size
    px = g.load()
    left, right, top, bottom = w, 0, h, 0
    step = max(1, min(w, h) // 200)
    for y in range(0, h, step):
        for x in range(0, w, step):
            if px[x, y] < 230:
                left, right = min(left, x), max(right, x)
                top, bottom = min(top, y), max(bottom, y)
    if right > left and bottom > top:
        mx, my = int((right - left) * 0.04), int((bottom - top) * 0.04)
        im = im.crop((max(0, left - mx), max(0, top - my), min(w, right + mx), min(h, bottom + my)))
    if max(im.size) > 1200:
        im.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    # Same promo strip handling as build_texture.py.
    w, h = im.size
    st = np.asarray(im.crop((0, 0, w, max(1, int(h * 0.08)))).convert("RGB")).reshape(-1, 3)
    bg = tuple(int(v) for v in np.median(st, axis=0))
    ImageDraw.Draw(im).rectangle((0, int(h * 0.78), w, h), fill=bg)
    return im


_LBP_OFF = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp32_from_bytes(data: bytes) -> np.ndarray | None:
    """Same cup crop + uniform-LBP-32 recipe as build_texture.py."""
    try:
        im = _prepare_texture_image(data)
        w, h = im.size
        x1, x2 = int(w * 0.12), int(w * 0.88)
        y1, y2 = int(h * 0.28), int(h * 0.76)
        crop = im.crop((x1, y1, x2, y2)).resize((128, 128), Image.Resampling.BILINEAR)
        g = np.asarray(crop.convert("L"), dtype=np.int16)
        hh, ww = g.shape
        c = g[1:-1, 1:-1]
        code = np.zeros_like(c, dtype=np.int32)
        for i, (dy, dx) in enumerate(_LBP_OFF):
            nb = g[1 + dy:hh - 1 + dy, 1 + dx:ww - 1 + dx]
            code |= (nb >= c).astype(np.int32) << i
        bits = ((code[:, :, None] >> np.arange(8)) & 1).astype(np.int8)
        trans = np.abs(np.diff(np.concatenate([bits, bits[:, :, :1]], axis=2), axis=2)).sum(axis=2)
        uni = np.where(trans <= 2, code, 256)
        hist, _ = np.histogram(uni, bins=32, range=(0, 257))
        hist = hist.astype(np.float32)
        return hist / (hist.sum() + 1e-8)
    except Exception:
        return None


def download_feature(url: str, kind: str):
    data = fetch_bytes(url)
    if data is None:
        return None
    return hsv18_from_bytes(data) if kind == "color" else lbp32_from_bytes(data)


# ---------- metrics ----------

def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def threshold_for_fpr(y: np.ndarray, score: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold whose empirical TRAIN diff FPR does not exceed target."""
    neg = score[y == 0]
    neg = neg[np.isfinite(neg)]
    if len(neg) == 0:
        return float("nan")
    vals = np.unique(neg)
    # Include +inf to represent the conservative zero-FPR option.
    candidates = np.concatenate([vals, [np.inf]])
    valid = []
    for t in candidates:
        fpr = float(np.mean(neg >= t))
        if fpr <= target_fpr + 1e-12:
            valid.append((float(t), fpr))
    if not valid:
        return float("inf")
    # smallest valid threshold maximizes recall while satisfying FPR on calibration data
    return min(valid, key=lambda x: x[0])[0]


def grouped_oof_metrics(df: pd.DataFrame, score_col: str, target_fpr: float, fixed_threshold: float,
                        n_splits: int = 5, n_boot: int = 1000, seed: int = 20261218) -> dict:
    sub = df[(df["verdict"].isin(["same", "diff"])) & pd.to_numeric(df[score_col], errors="coerce").notna()].copy()
    if sub.empty:
        return {"status": "no_scored_rows", "score_col": score_col}
    sub["y"] = (sub["verdict"] == "same").astype(int)
    groups = sub["group_id"].astype(str).to_numpy()
    y = sub["y"].to_numpy(dtype=int)
    score = pd.to_numeric(sub[score_col], errors="coerce").to_numpy(dtype=float)
    unique_groups = len(set(groups))
    class_groups = {int(c): len(set(groups[y == c])) for c in (0, 1)}
    k = min(n_splits, class_groups[0], class_groups[1])
    if k < 2:
        return {"status": "insufficient_class_groups", "score_col": score_col,
                "n": len(sub), "groups": unique_groups, "class_groups": class_groups}
    try:
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(sub)), y, groups))
    except Exception as exc:
        return {"status": f"split_error:{type(exc).__name__}:{exc}", "score_col": score_col,
                "n": len(sub), "groups": unique_groups, "class_groups": class_groups}

    oof_pred = np.full(len(sub), np.nan)
    oof_thr = np.full(len(sub), np.nan)
    fold_rows = []
    for fold, (tr, te) in enumerate(splits, 1):
        thr = threshold_for_fpr(y[tr], score[tr], target_fpr)
        pred = score[te] >= thr
        oof_pred[te] = pred.astype(float)
        oof_thr[te] = thr
        fold_rows.append({
            "fold": fold, "n_train": int(len(tr)), "n_test": int(len(te)),
            "train_groups": int(len(set(groups[tr]))), "test_groups": int(len(set(groups[te]))),
            "threshold_from_train": None if not np.isfinite(thr) else float(thr),
            "test_fpr": float(np.mean(pred[y[te] == 0])) if np.any(y[te] == 0) else None,
            "test_recall": float(np.mean(pred[y[te] == 1])) if np.any(y[te] == 1) else None,
            "test_auc": safe_auc(y[te], score[te]),
        })

    valid = np.isfinite(oof_pred)
    yp, sp, gp = y[valid], score[valid], groups[valid]
    pred = oof_pred[valid].astype(bool)
    realized_fpr = float(np.mean(pred[yp == 0])) if np.any(yp == 0) else float("nan")
    recall = float(np.mean(pred[yp == 1])) if np.any(yp == 1) else float("nan")
    auc = safe_auc(yp, sp)
    fixed_pred = sp >= fixed_threshold
    fixed_fpr = float(np.mean(fixed_pred[yp == 0])) if np.any(yp == 0) else float("nan")
    fixed_recall = float(np.mean(fixed_pred[yp == 1])) if np.any(yp == 1) else float("nan")

    # Group bootstrap of the out-of-fold predictions; resample connected product groups.
    rng = np.random.default_rng(seed)
    guniq = np.unique(gp)
    boot = []
    if n_boot > 0 and len(guniq) >= 10:
        group_indices = {g: np.where(gp == g)[0] for g in guniq}
        for _ in range(n_boot):
            sampled = rng.choice(guniq, size=len(guniq), replace=True)
            ix = np.concatenate([group_indices[g] for g in sampled])
            by, bs, bp = yp[ix], sp[ix], pred[ix]
            if len(np.unique(by)) < 2:
                continue
            fixed_b = bs >= fixed_threshold
            boot.append((safe_auc(by, bs),
                         float(np.mean(bp[by == 1])) if np.any(by == 1) else np.nan,
                         float(np.mean(bp[by == 0])) if np.any(by == 0) else np.nan,
                         float(np.mean(fixed_b[by == 1])) if np.any(by == 1) else np.nan,
                         float(np.mean(fixed_b[by == 0])) if np.any(by == 0) else np.nan))
    def ci(col: int):
        vals = np.array([x[col] for x in boot], dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 30:
            return None
        return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]

    return {
        "status": "ok", "score_col": score_col, "target_train_fpr": target_fpr,
        "fixed_threshold": fixed_threshold,
        "n": int(len(sub)), "same": int(y.sum()), "diff": int((1-y).sum()),
        "groups": int(unique_groups), "class_groups": class_groups, "folds": fold_rows,
        "grouped_oof_auc": auc, "grouped_oof_recall_at_target_fpr": recall,
        "grouped_oof_realized_fpr": realized_fpr,
        "fixed_threshold_recall": fixed_recall, "fixed_threshold_fpr": fixed_fpr,
        "bootstrap_group_replicates": int(len(boot)),
        "auc_95ci": ci(0), "recall_95ci": ci(1), "fpr_95ci": ci(2),
        "fixed_recall_95ci": ci(3), "fixed_fpr_95ci": ci(4),
        "note": "Threshold is selected on each fold's training groups and evaluated on held-out groups; bootstrap resamples connected product groups.",
    }


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description="Audit v4 image pair features (read-only)")
    ap.add_argument("--pairs", required=True, help="Full labeled-pair CSV export")
    ap.add_argument("--ods-map", default="", help="Optional ODS product_id mapping CSV")
    ap.add_argument("--jst-map", default="", help="Optional JST i_id mapping CSV")
    ap.add_argument("--index-dir", required=True, help="image_index_dinov3_ft_v4")
    ap.add_argument("--out-dir", default="offline_v4_audit")
    ap.add_argument("--verify-n", type=int, default=0, help="Recompute this many random color/texture rows from image URLs")
    ap.add_argument("--fetch-multi-color", action="store_true", help="Download extra JST multi images and compute matching HSV-18 features")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    pair_path, idx_dir, out_dir = Path(args.pairs), Path(args.index_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    required_files = ["meta.json", "keys.json", "vectors.npy", "color.npy", "texture.npy", "jst_multi.npz"]
    missing = [f for f in required_files if not (idx_dir / f).exists()]
    if missing:
        raise SystemExit(f"Missing index files in {idx_dir}: {missing}")

    pairs = read_csv(pair_path)
    for c in ("pair_key", "verdict", "index_version", "market_img_url", "own_img_url"):
        if c not in pairs.columns:
            raise SystemExit(f"CSV missing required column: {c}")
    # Add columns if earlier export omitted optional metadata.
    for c in ("run_id", "market_source_type", "market_source_key", "own_source_key", "tag"):
        if c not in pairs.columns:
            pairs[c] = ""

    meta = json.loads((idx_dir / "meta.json").read_text(encoding="utf-8"))
    keys = json.loads((idx_dir / "keys.json").read_text(encoding="utf-8"))
    V = np.load(idx_dir / "vectors.npy", mmap_mode="r")
    C = np.load(idx_dir / "color.npy", mmap_mode="r")
    T = np.load(idx_dir / "texture.npy", mmap_mode="r")
    color_meta = json.loads((idx_dir / "color.meta.json").read_text(encoding="utf-8")) if (idx_dir / "color.meta.json").exists() else {}
    texture_meta = json.loads((idx_dir / "texture.meta.json").read_text(encoding="utf-8")) if (idx_dir / "texture.meta.json").exists() else {}
    z = np.load(idx_dir / "jst_multi.npz", allow_pickle=True)
    MV, MK = z["vectors"], z["keys"]

    if meta.get("version") != "dinov3-ftv4-20261218":
        raise SystemExit(f"Expected active v4 version, got {meta.get('version')!r}")
    if len(keys) != 25477 or V.shape != (25477, 1024):
        raise SystemExit(f"Unexpected v4 keys/vectors: len(keys)={len(keys)}, V.shape={V.shape}")
    if C.shape != (len(keys), 18) or T.shape != (len(keys), 32):
        raise SystemExit(f"Unexpected auxiliary feature shapes: color={C.shape}, texture={T.shape}")
    if MV.shape != (1260, 1024) or MK.shape != (1260, 2):
        raise SystemExit(f"Unexpected JST multi shapes: vectors={MV.shape}, keys={MK.shape}")

    # Key maps. Keep all rows per key to surface unexpected duplicates.
    key_to_idxs: dict[tuple[str, str], list[int]] = {}
    style_to_idxs: dict[str, list[int]] = {}
    url_to_idxs: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        st, sk = sstr(k.get("source_type")), sstr(k.get("source_key"))
        key_to_idxs.setdefault((st, sk), []).append(i)
        sc = sstr(k.get("style_code"))
        if sc:
            style_to_idxs.setdefault(sc, []).append(i)
        u = clean_url(k.get("img_url", ""))
        if u:
            url_to_idxs.setdefault(u, []).append(i)

    multi_by_style: dict[str, list[int]] = {}
    multi_urls: list[str] = []
    multi_style = []
    for i, row in enumerate(MK.tolist()):
        sc, u = sstr(row[0]), clean_url(row[1])
        multi_by_style.setdefault(sc, []).append(i)
        multi_urls.append(u)
        multi_style.append(sc)

    # Optional identity maps are used for audit diagnostics only; no fuzzy key merging.
    ods_map_rows = None
    jst_map_rows = None
    if args.ods_map:
        ods_map_rows = read_csv(Path(args.ods_map))
    if args.jst_map:
        jst_map_rows = read_csv(Path(args.jst_map))

    # Build pair records and connected product/image components.
    uf = UnionFind()
    recs = []
    mapping_issues = []
    for ri, row in pairs.iterrows():
        try:
            pk_type, pk_market_key, right = parse_pair_key(row["pair_key"])
            right_type, right_key = parse_right(right)
        except Exception as exc:
            mapping_issues.append({"row": int(ri), "pair_key": row.get("pair_key", ""), "issue": str(exc)})
            continue

        mt = sstr(row.get("market_source_type")) or pk_type
        mk = sstr(row.get("market_source_key")) or pk_market_key
        # Detect CSV/pair_key disagreement rather than silently choosing one.
        if mt != pk_type or mk != pk_market_key:
            mapping_issues.append({"row": int(ri), "pair_key": row["pair_key"],
                                   "issue": "market_source_fields_disagree_with_pair_key",
                                   "csv_type": mt, "pair_type": pk_type,
                                   "csv_key": mk, "pair_key_value": pk_market_key})
        # JST marker in pair_key is authoritative for business line.
        is_jst = right_type == "jst" or "|jst:" in sstr(row["pair_key"])
        business_line = "jst" if is_jst else "own"
        cand_type = "jst" if is_jst else "ods"
        cand_key = sstr(row.get("own_source_key")) or right_key
        # Right token must map to expected source key. Use exact key, then exact style_code fallback.
        if is_jst:
            main_idxs = key_to_idxs.get(("jst", cand_key), [])
            if not main_idxs:
                main_idxs = [i for i in style_to_idxs.get(cand_key, []) if sstr(keys[i].get("source_type")) == "jst"]
        else:
            main_idxs = key_to_idxs.get(("ods", cand_key), [])

        market_idxs = key_to_idxs.get((mt, mk), [])
        market_url = clean_url(row.get("market_img_url", ""))
        own_url = clean_url(row.get("own_img_url", ""))

        # For market items, allow exact URL fallback only if key mapping is missing;
        # URL fallback remains explicitly flagged, not treated as a normal key hit.
        market_fallback = False
        if not market_idxs and market_url:
            market_idxs = [i for i in url_to_idxs.get(market_url, [])
                           if sstr(keys[i].get("source_type")) == mt]
            market_fallback = bool(market_idxs)

        main_idxs_source = "exact_source_key" if main_idxs else "missing"
        if not main_idxs and own_url:
            main_idxs = [i for i in url_to_idxs.get(own_url, [])
                         if sstr(keys[i].get("source_type")) == cand_type]
            main_idxs_source = "exact_url_fallback" if main_idxs else "missing"

        # Pair graph: same source item / same URL / same labeled pair connect groups.
        mn, cn = item_node(mt, mk), item_node(cand_type, cand_key)
        uf.union(mn, url_node(market_url)) if market_url else uf.add(mn)
        uf.union(cn, url_node(own_url)) if own_url else uf.add(cn)
        uf.union(mn, cn)
        # All extra JST images for a style attach to its product identity node.
        if is_jst:
            for mi in multi_by_style.get(cand_key, []):
                u = multi_urls[mi]
                if u:
                    uf.union(cn, url_node(u))

        recs.append({
            "source_row": int(ri), "pair_key": sstr(row["pair_key"]),
            "verdict": sstr(row["verdict"]).lower(),
            "legacy_index_version": sstr(row.get("index_version")),
            "run_id": sstr(row.get("run_id")), "tag": sstr(row.get("tag")),
            "market_source_type": mt, "market_source_key": mk,
            "business_line": business_line, "candidate_source_type": cand_type,
            "candidate_source_key": cand_key,
            "market_img_url": market_url, "own_img_url": own_url,
            "market_idxs": market_idxs, "candidate_idxs": main_idxs,
            "candidate_mapping": main_idxs_source, "market_url_fallback": market_fallback,
            "multi_idxs": multi_by_style.get(cand_key, []) if is_jst else [],
            "uf_market_node": mn, "uf_candidate_node": cn,
        })

    # Optional feature alignment sample checks (recompute image descriptors from URL).
    verify_rows = []
    if args.verify_n > 0:
        color_candidates = []
        texture_candidates = []
        for i, k in enumerate(keys):
            u = clean_url(k.get("img_url", ""))
            if not u:
                continue
            if float(np.abs(C[i]).sum()) > 0:
                color_candidates.append((i, u))
            if float(np.abs(T[i]).sum()) > 0:
                texture_candidates.append((i, u))
        rng = random.Random(args.seed)
        rng.shuffle(color_candidates)
        rng.shuffle(texture_candidates)
        sample_flags: dict[int, dict[str, Any]] = {}
        for i, u in color_candidates[:args.verify_n]:
            sample_flags.setdefault(i, {"url": u, "color_ok": False, "texture_ok": False})["color_ok"] = True
        for i, u in texture_candidates[:args.verify_n]:
            sample_flags.setdefault(i, {"url": u, "color_ok": False, "texture_ok": False})["texture_ok"] = True
        candidates = [(i, x["url"], x["color_ok"], x["texture_ok"]) for i, x in sample_flags.items()]

        def verify_one(item):
            i, u, c_ok, t_ok = item
            data = fetch_bytes(u)
            if not data:
                return {"index": i, "url": u, "download_ok": False}
            out = {"index": i, "url": u, "download_ok": True}
            if c_ok:
                cf = hsv18_from_bytes(data)
                if cf is not None:
                    out["color_cosine_to_saved"] = l2dot(cf, np.asarray(C[i]))
                    out["color_max_abs_diff"] = float(np.max(np.abs(cf - np.asarray(C[i]))))
            if t_ok:
                tf = lbp32_from_bytes(data)
                if tf is not None:
                    out["texture_max_abs_diff"] = float(np.max(np.abs(tf - np.asarray(T[i]))))
                    out["texture_intersection_to_saved"] = hist_intersection(tf, np.asarray(T[i]))
            return out

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(verify_one, x) for x in candidates]
            for f in as_completed(futs):
                verify_rows.append(f.result())

    # Multi-image HSV feature extraction: only URLs actually used by labeled JST styles.
    multi_color_cache: dict[str, np.ndarray | None] = {}
    need_multi_urls = sorted({multi_urls[i] for r in recs for i in r["multi_idxs"] if multi_urls[i]})
    if args.fetch_multi_color and need_multi_urls:
        print(f"Computing HSV-18 for {len(need_multi_urls)} unique JST multi-image URLs...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futmap = {ex.submit(download_feature, u, "color"): u for u in need_multi_urls}
            for f in as_completed(futmap):
                u = futmap[f]
                try:
                    multi_color_cache[u] = f.result()
                except Exception:
                    multi_color_cache[u] = None
    else:
        for u in need_multi_urls:
            multi_color_cache[u] = None

    # Calculate pair features.
    out_rows = []
    for r in recs:
        m_idxs = r["market_idxs"]
        c_idxs = r["candidate_idxs"]
        qidx = m_idxs[0] if m_idxs else None
        qvec = np.asarray(V[qidx], dtype=np.float32) if qidx is not None else None
        qcol = np.asarray(C[qidx], dtype=np.float32) if qidx is not None else None
        qtex = np.asarray(T[qidx], dtype=np.float32) if qidx is not None else None

        d = {k: r[k] for k in ("source_row", "pair_key", "verdict", "legacy_index_version", "run_id", "tag",
                               "market_source_type", "market_source_key", "business_line",
                               "candidate_source_type", "candidate_source_key", "candidate_mapping")}
        # Preserve historical snapshots as provenance only; never use them as v4 scores.
        raw_pair_row = pairs.iloc[r["source_row"]]
        d["legacy_score"] = sstr(raw_pair_row.get("score"))
        d["legacy_score_at_judge"] = sstr(raw_pair_row.get("score_at_judge"))
        d["market_index_found"] = qidx is not None
        d["candidate_index_found"] = bool(c_idxs)
        d["market_url_fallback_used"] = r["market_url_fallback"]
        d["jst_multi_image_count"] = len(r["multi_idxs"])
        d["color_valid_market"] = bool(qcol is not None and np.abs(qcol).sum() > 0)
        d["texture_valid_market"] = bool(qtex is not None and np.abs(qtex).sum() > 0)

        if qidx is None:
            d.update({"v4_struct_score": np.nan, "hsv_main_score": np.nan, "texture_main_score": np.nan,
                      "jst_all_struct_max": np.nan, "jst_multi_struct_max": np.nan,
                      "jst_main_fused_max": np.nan, "jst_multi_fused_max": np.nan,
                      "jst_business_score": np.nan, "jst_business_score_server_fallback": np.nan,
                      "jst_business_score_color_coverage": 0.0, "jst_best_image_source": "missing_market"})
            out_rows.append(d)
            continue

        if r["business_line"] == "own":
            cidx = c_idxs[0] if c_idxs else None
            sv = l2dot(qvec, np.asarray(V[cidx], dtype=np.float32)) if cidx is not None else np.nan
            cv = l2dot(qcol, np.asarray(C[cidx], dtype=np.float32)) if cidx is not None else np.nan
            tv = hist_intersection(qtex, np.asarray(T[cidx], dtype=np.float32)) if cidx is not None else np.nan
            d.update({"v4_struct_score": sv, "hsv_main_score": cv, "texture_main_score": tv,
                      "jst_all_struct_max": np.nan, "jst_multi_struct_max": np.nan,
                      "jst_main_fused_max": np.nan, "jst_multi_fused_max": np.nan,
                      "jst_business_score": np.nan, "jst_business_score_server_fallback": np.nan,
                      "jst_business_score_color_coverage": np.nan,
                      "jst_best_image_source": "own_single_pair" if cidx is not None else "missing_candidate"})
        else:
            # Candidate image set = every main-index image for exact style + every v4 jst_multi image.
            img_candidates = []
            for cidx in c_idxs:
                sv = l2dot(qvec, np.asarray(V[cidx], dtype=np.float32))
                cv = l2dot(qcol, np.asarray(C[cidx], dtype=np.float32))
                tv = hist_intersection(qtex, np.asarray(T[cidx], dtype=np.float32))
                img_candidates.append((sv, cv, tv, "main", cidx, sstr(keys[cidx].get("img_url"))))
            multi_struct = []
            for mi in r["multi_idxs"]:
                sv = l2dot(qvec, np.asarray(MV[mi], dtype=np.float32))
                u = multi_urls[mi]
                cf = multi_color_cache.get(u)
                cv = l2dot(qcol, cf) if cf is not None else np.nan
                img_candidates.append((sv, cv, np.nan, "multi", mi, u))
                multi_struct.append(sv)

            # Strict business score: each image must have both structure and HSV;
            # only then apply 0.9*structure + 0.1*HSV, followed by max over images.
            # A separate fallback score mirrors the code path that uses structure
            # when a color vector is missing. Never mix fallback into the strict score.
            fused_strict = []
            fused_fallback = []
            for sv, cv, tv, src, ix, u in img_candidates:
                fs = (0.9 * sv + 0.1 * cv) if (np.isfinite(sv) and np.isfinite(cv)) else np.nan
                fb = fs if np.isfinite(fs) else (sv if np.isfinite(sv) else np.nan)
                fused_strict.append((fs, sv, cv, src, ix, u, tv))
                fused_fallback.append((fb, sv, cv, src, ix, u, tv))
            valid_strict = [x for x in fused_strict if np.isfinite(x[0])]
            valid_fallback = [x for x in fused_fallback if np.isfinite(x[0])]
            best = max(valid_strict, key=lambda x: x[0]) if valid_strict else None
            best_fallback = max(valid_fallback, key=lambda x: x[0]) if valid_fallback else None
            all_struct = [x[0] for x in img_candidates if np.isfinite(x[0])]
            main_fused = [x[0] for x in fused_strict if x[3] == "main" and np.isfinite(x[0])]
            multi_fused = [x[0] for x in fused_strict if x[3] == "multi" and np.isfinite(x[0])]
            valid_color_n = sum(1 for x in img_candidates if np.isfinite(x[1]) and np.isfinite(x[0]))
            total_n = len(img_candidates)
            d.update({
                "v4_struct_score": best[1] if best else np.nan,
                "hsv_main_score": best[2] if best else np.nan,
                "texture_main_score": best[6] if best else np.nan,
                "jst_all_struct_max": max(all_struct, default=np.nan),
                "jst_multi_struct_max": max([x for x in multi_struct if np.isfinite(x)], default=np.nan),
                "jst_main_fused_max": max(main_fused, default=np.nan),
                "jst_multi_fused_max": max(multi_fused, default=np.nan),
                "jst_business_score": best[0] if best else np.nan,
                "jst_business_score_server_fallback": best_fallback[0] if best_fallback else np.nan,
                "jst_business_score_color_coverage": valid_color_n / total_n if total_n else 0.0,
                "jst_best_image_source": best[3] if best else (best_fallback[3] if best_fallback else "no_valid_candidate"),
            })
        out_rows.append(d)

    feat_df = pd.DataFrame(out_rows)

    # Assign connected component IDs after all pair edges have been added.
    root_to_gid = {}
    for r in recs:
        root = uf.find(r["uf_market_node"])
        if root not in root_to_gid:
            root_to_gid[root] = f"G{len(root_to_gid)+1:04d}"
    gid_by_pair = {r["pair_key"]: root_to_gid[uf.find(r["uf_market_node"])] for r in recs}
    feat_df["group_id"] = feat_df["pair_key"].map(gid_by_pair)

    # Attach URL/mapping coverage and auxiliary validation information.
    if args.ods_map and ods_map_rows is not None:
        ods_ids = set(ods_map_rows.get("product_id", pd.Series(dtype=str)).map(sstr))
        feat_df["ods_identity_map_found"] = feat_df.apply(
            lambda x: x["candidate_source_key"] in ods_ids if x["business_line"] == "own" else np.nan, axis=1)
    if args.jst_map and jst_map_rows is not None:
        jst_ids = set(jst_map_rows.get("i_id", pd.Series(dtype=str)).map(sstr))
        feat_df["jst_identity_map_found"] = feat_df.apply(
            lambda x: x["candidate_source_key"] in jst_ids if x["business_line"] == "jst" else np.nan, axis=1)

    pair_out = out_dir / "pair_features_v4.csv"
    feat_df.to_csv(pair_out, index=False, encoding="utf-8-sig")

    # Integrity summaries.
    texture_nonzero_by_source = {}
    color_nonzero_by_source = {}
    for st in sorted({sstr(k.get("source_type")) for k in keys}):
        ix = [i for i, k in enumerate(keys) if sstr(k.get("source_type")) == st]
        texture_nonzero_by_source[st] = {"rows": len(ix), "nonzero": int(sum(np.abs(T[i]).sum() > 0 for i in ix))}
        color_nonzero_by_source[st] = {"rows": len(ix), "nonzero": int(sum(np.abs(C[i]).sum() > 0 for i in ix))}

    def validation_summary(kind: str):
        rows = [x for x in verify_rows if x.get("download_ok")]
        if kind == "color":
            vals = [x["color_cosine_to_saved"] for x in rows if "color_cosine_to_saved" in x]
            diffs = [x["color_max_abs_diff"] for x in rows if "color_max_abs_diff" in x]
            return {"n_compared": len(vals), "cosine_median": float(np.median(vals)) if vals else None,
                    "cosine_min": float(np.min(vals)) if vals else None,
                    "max_abs_diff_median": float(np.median(diffs)) if diffs else None}
        vals = [x["texture_max_abs_diff"] for x in rows if "texture_max_abs_diff" in x]
        inter = [x["texture_intersection_to_saved"] for x in rows if "texture_intersection_to_saved" in x]
        return {"n_compared": len(vals), "max_abs_diff_median": float(np.median(vals)) if vals else None,
                "max_abs_diff_max": float(np.max(vals)) if vals else None,
                "intersection_median": float(np.median(inter)) if inter else None}

    group_sizes = feat_df.groupby("group_id").size().sort_values(ascending=False) if len(feat_df) else pd.Series(dtype=int)
    report = {
        "index_meta": meta,
        "index_shapes": {"keys": len(keys), "vectors": list(V.shape), "color": list(C.shape),
                         "texture": list(T.shape), "jst_multi_vectors": list(MV.shape), "jst_multi_keys": list(MK.shape)},
        "auxiliary_meta": {"color": color_meta, "texture": texture_meta},
        "pair_input": {"rows": int(len(pairs)), "verdict_counts": pairs["verdict"].value_counts(dropna=False).to_dict(),
                        "legacy_versions": pairs["index_version"].value_counts(dropna=False).to_dict()},
        "mapping": {"parsed_rows": len(recs), "issues": mapping_issues[:100], "issue_count": len(mapping_issues),
                    "market_index_missing": int((~feat_df["market_index_found"]).sum()),
                    "candidate_index_missing": int((~feat_df["candidate_index_found"]).sum()),
                    "url_fallback_count": int(feat_df["market_url_fallback_used"].sum())},
        "auxiliary_feature_coverage_by_source": {"color": color_nonzero_by_source, "texture": texture_nonzero_by_source},
        "auxiliary_alignment_sample_check": {"n_requested": args.verify_n, "n_downloaded": sum(1 for x in verify_rows if x.get("download_ok")),
                                               "color": validation_summary("color"), "texture": validation_summary("texture")},
        "multi_image": {"rows": int(len(MK)), "unique_styles": int(len(multi_by_style)),
                        "styles_in_labeled_jst_pairs": int(len({r["candidate_source_key"] for r in recs if r["business_line"] == "jst" and r["multi_idxs"]})),
                        "unique_multi_urls_used": len(need_multi_urls),
                        "multi_hsv_computed": int(sum(v is not None for v in multi_color_cache.values())),
                        "multi_hsv_failed_or_skipped": int(sum(v is None for v in multi_color_cache.values()))},
        "groups": {"count": int(feat_df["group_id"].nunique()) if len(feat_df) else 0,
                   "single_row_groups": int((group_sizes == 1).sum()) if len(group_sizes) else 0,
                   "multi_row_groups": int((group_sizes > 1).sum()) if len(group_sizes) else 0,
                   "largest_10": group_sizes.head(10).to_dict()},
        "score_coverage": {c: int(pd.to_numeric(feat_df[c], errors="coerce").notna().sum())
                           for c in ("v4_struct_score", "hsv_main_score", "texture_main_score", "jst_all_struct_max",
                                     "jst_multi_struct_max", "jst_main_fused_max", "jst_multi_fused_max", "jst_business_score",
                                     "jst_business_score_server_fallback")},
        "notes": [
            "score and score_at_judge from the legacy export are retained only as provenance columns if present; neither is used to compute current v4 scores.",
            "Own-line score is the directly labeled ODS pair's v4 structure cosine.",
            "JST business score is max over each JST main/multi image of 0.9*structure + 0.1*HSV when color is present; if color is missing for an image, it falls back to structure and coverage is reported. Extra multi-image HSV is recomputed from URL only when --fetch-multi-color is enabled.",
            "Texture is exported for audit only. Do not use it in E1 until sample recomputation confirms its row alignment and coverage.",
            "Group IDs connect market item, own/JST item, and their image URLs; this is a conservative no-leakage grouping graph, not a ground-truth same-style clustering.",
        ],
    }

    # Add grouped OOF metrics for the v4 score columns, each business line separately.
    metrics = {}
    targets = {"own": ("v4_struct_score", 0.03, 0.77), "jst": ("jst_business_score", 0.09, 0.68)}
    for line, (col, fpr, fixed_thr) in targets.items():
        line_df = feat_df[feat_df["business_line"] == line].copy()
        metrics[line] = grouped_oof_metrics(line_df, col, fpr, fixed_thr, args.folds, args.bootstrap, args.seed)
        # Batch/source stratification: fixed score AUC only; small subsets may be underpowered.
        strata = {}
        for fld in ("legacy_index_version", "market_source_type", "run_id", "tag"):
            for val, g in line_df.groupby(fld, dropna=False):
                yy = (g["verdict"] == "same").astype(int).to_numpy()
                ss = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(ss) & g["verdict"].isin(["same", "diff"]).to_numpy()
                yv, sv = yy[ok], ss[ok]
                strata[f"{fld}={val}"] = {"n": int(ok.sum()), "same": int(np.sum(yv == 1)),
                                           "diff": int(np.sum(yv == 0)), "auc": safe_auc(yv, sv),
                                           "fixed_threshold": fixed_thr,
                                           "fixed_recall": float(np.mean(sv[yv == 1] >= fixed_thr)) if np.any(yv == 1) else None,
                                           "fixed_fpr": float(np.mean(sv[yv == 0] >= fixed_thr)) if np.any(yv == 0) else None}
        for (ver, src), g in line_df.groupby(["legacy_index_version", "market_source_type"], dropna=False):
            yy = (g["verdict"] == "same").astype(int).to_numpy()
            ss = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(ss) & g["verdict"].isin(["same", "diff"]).to_numpy()
            yv, sv = yy[ok], ss[ok]
            strata[f"legacy_index_version={ver}|market_source_type={src}"] = {
                "n": int(ok.sum()), "same": int(np.sum(yv == 1)), "diff": int(np.sum(yv == 0)),
                "auc": safe_auc(yv, sv), "fixed_threshold": fixed_thr,
                "fixed_recall": float(np.mean(sv[yv == 1] >= fixed_thr)) if np.any(yv == 1) else None,
                "fixed_fpr": float(np.mean(sv[yv == 0] >= fixed_thr)) if np.any(yv == 0) else None,
            }
        metrics[line]["stratified_auc"] = strata
        if line == "jst":
            metrics["jst_server_fallback_sensitivity"] = grouped_oof_metrics(
                line_df, "jst_business_score_server_fallback", fpr, fixed_thr,
                args.folds, args.bootstrap, args.seed)

    (out_dir / "v4_integrity_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out_dir / "v4_grouped_oof_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if verify_rows:
        pd.DataFrame(verify_rows).to_csv(out_dir / "feature_alignment_sample_check.csv", index=False, encoding="utf-8-sig")
    if mapping_issues:
        pd.DataFrame(mapping_issues).to_csv(out_dir / "mapping_issues.csv", index=False, encoding="utf-8-sig")

    print("\nE0 audit completed (read-only).")
    print(f"Pair features: {pair_out}")
    print(f"Integrity report: {out_dir / 'v4_integrity_report.json'}")
    print(f"Grouped OOF metrics: {out_dir / 'v4_grouped_oof_metrics.json'}")
    print(json.dumps({"parsed": len(recs), "groups": report["groups"]["count"],
                      "market_missing": report["mapping"]["market_index_missing"],
                      "candidate_missing": report["mapping"]["candidate_index_missing"],
                      "multi_hsv_computed": report["multi_image"]["multi_hsv_computed"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""生成 E2-A 人工审查文件（只读本地文件，不连数据库）。

输出：
  e2a_review/error_review_full_254.csv
  e2a_review/priority19_visual_checklist.csv
  e2a_review/contact_sheets/priority19_contact_1.jpg ...
  e2a_review/individual/P01_....jpg ...
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
OUT = BASE / "e2a_review"
(OUT / "contact_sheets").mkdir(parents=True, exist_ok=True)
(OUT / "individual").mkdir(parents=True, exist_ok=True)
P2_CACHE = BASE / "p2_cache"

PAIRS_CSV = Path("C:/Users/HZ/Desktop/无标题.csv")
REVIEW_CSV = BASE / "offline_e1_eval/e1_error_review_queue.csv"
OOF_CSV = BASE / "offline_e1_eval/e1_oof_predictions.csv"
E0_CSV = BASE / "offline_v4_audit/pair_features_v4.csv"
IDX = BASE / "image_index_dinov3_ft_v4"


def s(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def to_bool(v) -> bool:
    return s(v).lower() in ("true", "1", "1.0", "yes", "y")


def clean_url(u: str) -> str:
    u = s(u)
    return "https:" + u if u.startswith("//") else u


def cache_path(url: str) -> Path:
    return P2_CACHE / (hashlib.sha1(clean_url(url).encode("utf-8")).hexdigest() + ".img")


def open_cached(url: str) -> Image.Image | None:
    u = clean_url(url)
    if not u:
        return None
    p = cache_path(u)
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            return None
    return None


def split_pair(pk: str):
    left, right = pk.split("|", 1)
    st, sk = left.split(":", 1)
    if right.startswith("jst:"):
        return st, sk, "jst", right[4:]
    return st, sk, "ods", right


def pick_font(size: int):
    for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def wrap_text(text: str, width: int, font) -> str:
    lines = []
    cur = ""
    for ch in text:
        test = cur + ch
        if cur and font.getlength(test) > width:
            lines.append(cur)
            cur = ch
        else:
            cur = test
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def fit_thumb(im: Image.Image, size=(260, 260)) -> Image.Image:
    canvas = Image.new("RGB", size, "white")
    th = ImageOps.contain(im, size, Image.Resampling.LANCZOS)
    canvas.paste(th, ((size[0] - th.width) // 2, (size[1] - th.height) // 2))
    return canvas


def main():
    pairs = pd.read_csv(PAIRS_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    review = pd.read_csv(REVIEW_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    oof = pd.read_csv(OOF_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    e0 = pd.read_csv(E0_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)

    oof["baseline_pred_b"] = oof["baseline_pred"].map(to_bool)
    oof["e1_pred_b"] = oof["e1_pred"].map(to_bool)
    oof["baseline_score_n"] = pd.to_numeric(oof["baseline_score"], errors="coerce")
    oof["e1_score_n"] = pd.to_numeric(oof["e1_score"], errors="coerce")
    votes = oof.groupby("pair_key", as_index=False).agg(
        vote_repeats=("pair_key", "size"),
        baseline_pos_votes=("baseline_pred_b", "sum"),
        e1_pos_votes=("e1_pred_b", "sum"),
        baseline_score_mean=("baseline_score_n", "mean"),
        e1_score_mean=("e1_score_n", "mean"),
        group_id=("group_id", "first"),
        run_id=("run_id", "first"),
        tag=("tag", "first"),
    )
    votes["baseline_pos_rate"] = votes["baseline_pos_votes"] / votes["vote_repeats"]
    votes["e1_pos_rate"] = votes["e1_pos_votes"] / votes["vote_repeats"]
    votes["baseline_majority"] = np.where(votes["baseline_pos_votes"] >= 3, "pos", "neg")
    votes["e1_majority"] = np.where(votes["e1_pos_votes"] >= 3, "pos", "neg")
    votes["vote_disagreement"] = votes["baseline_majority"] != votes["e1_majority"]

    e0cols = ["pair_key", "candidate_source_key", "group_id"]
    e0small = e0[e0cols].drop_duplicates("pair_key")
    full = review.merge(votes.drop(columns=["group_id"]), on="pair_key", how="left")
    full = full.merge(e0small, on="pair_key", how="left", suffixes=("", "_e0"))
    split = full["pair_key"].map(lambda x: split_pair(x) if "|" in x and ":" in x.split("|")[0] else ("", "", "", ""))
    full["market_source_type_split"] = [x[0] for x in split]
    full["market_key"] = [x[1] for x in split]
    full["candidate_type"] = [x[2] for x in split]
    full["candidate_key"] = [x[3] for x in split]
    full["candidate_key_e0"] = full["candidate_source_key"].fillna("")
    blank_cols = {
        "标签可信度": "", "拍摄差异": "", "商品区域质量": "", "结构差异": "",
        "颜色和工艺": "", "多图影响": "", "根因结论_主因": "", "根因结论_次因": "", "备注": "", "复核人": "", "复核日期": "",
    }
    for c, v in blank_cols.items():
        full[c] = v
    full.to_csv(OUT / "error_review_full_254.csv", index=False, encoding="utf-8-sig")

    # Priority 19: baseline positive/E1 negative same + baseline negative/E1 positive diff
    pr = full[full["vote_disagreement"] == True].copy()
    pr = pr[
        ((pr["verdict"] == "same") & (pr["baseline_majority"] == "pos") & (pr["e1_majority"] == "neg")) |
        ((pr["verdict"] == "diff") & (pr["baseline_majority"] == "neg") & (pr["e1_majority"] == "pos"))
    ].copy()
    pr = pr.sort_values(["business_line", "market_source_type", "vote_disagreement", "pair_key"], ascending=[True, True, False, True]).reset_index(drop=True)

    def reason(r):
        if r["verdict"] == "same":
            return "baseline 多数判同款、E1 多数判不同款：解释 E1 造成的同款漏召"
        return "baseline 多数判不同款、E1 多数判同款：解释 E1 新增误报"

    def question(r):
        if r["verdict"] == "diff":
            return "确认是否为结构近似真实难负例；同时检查标签、候选映射、图片选择是否错误"
        if r["business_line"] == "jst":
            return "打开主图与关联多图，检查 SKU/颜色/印花/包装差异；确认商品主体是否被文字或背景干扰"
        return "检查拍摄形态差异、商品区域大小、杯型/鸡心/下扒/肩带是否与候选一致"

    pr["priority_reason"] = pr.apply(reason, axis=1)
    pr["visual_question"] = pr.apply(question, axis=1)
    pr.insert(0, "priority_id", [f"P{i:02d}" for i in range(1, len(pr) + 1)])
    pr.to_csv(OUT / "priority19_visual_checklist.csv", index=False, encoding="utf-8-sig")
    print("review rows", len(full), "priority rows", len(pr))
    print(pr.groupby(["business_line", "verdict", "market_source_type"]).size().to_string())

    # Image URL maps
    keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
    keymap = {}
    stylemap = {}
    for k in keys:
        st, sk, sc = s(k.get("source_type")), s(k.get("source_key")), s(k.get("style_code"))
        keymap.setdefault((st, sk), k)
        if sc:
            stylemap.setdefault(sc, k)
    z = np.load(IDX / "jst_multi.npz", allow_pickle=True)
    MK = z["keys"]
    multi_by_style = {}
    for row in MK.tolist():
        multi_by_style.setdefault(s(row[0]), []).append(s(row[1]))

    pairs_by_key = pairs.set_index("pair_key", drop=False).to_dict(orient="index")

    font_small = pick_font(18)
    font_med = pick_font(22)
    font_big = pick_font(26)
    img_w, img_h, label_h, header_h = 300, 300, 42, 96
    col_gap, row_gap = 12, 18
    ncol = 4
    sheet_w = 24 + ncol * img_w + (ncol - 1) * col_gap + 24
    row_h = header_h + img_h + label_h + row_gap

    individual_paths = []
    for pos, (_, r) in enumerate(pr.iterrows(), 1):
        pk = r["pair_key"]
        p = pairs_by_key.get(pk, {})
        market_url = clean_url(p.get("market_img_url", ""))
        st, mk, ct, ck = split_pair(pk)
        cand_key = s(r.get("candidate_key_e0")) or ck
        cand_url = ""
        multi_urls = []
        if ct == "jst":
            k = keymap.get(("jst", cand_key)) or stylemap.get(cand_key)
            if k:
                cand_url = clean_url(k.get("img_url", ""))
            multi_urls = [u for u in multi_by_style.get(cand_key, []) if u and u != cand_url][:2]
        else:
            k = keymap.get(("ods", cand_key))
            if k:
                cand_url = clean_url(k.get("img_url", ""))
            if not cand_url:
                cand_url = clean_url(p.get("own_img_url", ""))

        imgs = [open_cached(market_url), open_cached(cand_url)] + [open_cached(u) for u in multi_urls]
        # If JST multi images exist but query/main missing, still build with blanks.
        thumbs = [fit_thumb(im) if im is not None else Image.new("RGB", (img_w, img_h), "#f2f2f2") for im in imgs[:4]]
        while len(thumbs) < 4:
            thumbs.append(Image.new("RGB", (img_w, img_h), "#f2f2f2"))
        labels = ["market / query", "candidate main"] + [f"multi {i}" for i in range(1, len(multi_urls) + 1)]
        while len(labels) < 4:
            labels.append("")

        w = sheet_w
        h = header_h + img_h + label_h + 24
        canvas = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(canvas)
        head = f"{r['priority_id']}  {r['business_line']} / {r['market_source_type']}  verdict={r['verdict']}"
        d.text((24, 10), head, fill="black", font=font_big)
        pk_lines = wrap_text(s(pk), w - 48, font_small)
        d.multiline_text((24, 44), pk_lines, fill="#333333", font=font_small, spacing=3)
        y = header_h
        x = 24
        for i, (th, lab) in enumerate(zip(thumbs, labels)):
            canvas.paste(th, (x, y))
            d.text((x, y + img_h + 8), lab, fill="black", font=font_med)
            x += img_w + col_gap
        d.multiline_text((24, y + img_h + label_h - 2), f"votes: baseline {r['baseline_pos_votes']}/{r['vote_repeats']} pos | E1 {r['e1_pos_votes']}/{r['vote_repeats']} pos", fill="#555555", font=font_small)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", s(pk))[:120]
        ipath = OUT / "individual" / f"{r['priority_id']}_{safe}.jpg"
        canvas.save(ipath, quality=92)
        individual_paths.append((r["priority_id"], ipath, canvas))

    # Contact sheets, 7 rows each
    for si, start in enumerate(range(0, len(individual_paths), 7), 1):
        chunk = individual_paths[start:start + 7]
        sheet = Image.new("RGB", (sheet_w, row_h * len(chunk) + 24), "white")
        for j, (_, _, im) in enumerate(chunk):
            sheet.paste(im, (0, 12 + j * row_h))
        spath = OUT / "contact_sheets" / f"priority19_contact_{si}.jpg"
        sheet.save(spath, quality=90)
        print("wrote", spath)

    print("wrote", OUT / "error_review_full_254.csv")
    print("wrote", OUT / "priority19_visual_checklist.csv")
    print("individual images", len(individual_paths))


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Build human identity review package for third-batch confirmed pairs.

Images are taken from p2_cache by URL hash. No model judgement is made here.
"""
from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
SRC = BASE / "offline_e2a/experiments/features_v2_coverage/third_batch_mapping_audit_v1/pair_mapping_audit.csv"
DESK = Path("C:/Users/HZ/Desktop/无标题.csv")
CACHE = BASE / "p2_cache"
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/third_batch_identity_review_v1"
OUT.mkdir(parents=True, exist_ok=True)
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def font(sz):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def uhash(u):
    return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()


def load_img(u, box=(320, 320)):
    p = CACHE / (uhash(u) + ".img")
    if not p.exists():
        im = Image.new("RGB", box, "gray")
        d = ImageDraw.Draw(im)
        d.text((10, 10), "image missing", fill="black", font=font(18))
        return im
    im = Image.open(p).convert("RGB")
    im.thumbnail(box, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", box, "white")
    canvas.paste(im, ((box[0]-im.width)//2, (box[1]-im.height)//2))
    return canvas


def wrap(s, n):
    return "\n".join(textwrap.wrap(str(s or ""), width=n)[:4])


def sheet(group, rows, path, title):
    header = 96
    rowh = 370
    W = 1320
    H = header + rowh * len(rows)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((16, 10), title, fill="black", font=font(26))
    d.text((16, 48), "Left=market image | Right=JST candidate image | Please judge product identity, not just image similarity", fill="black", font=font(18))
    for i, (_, r) in enumerate(rows.iterrows()):
        y = header + i * rowh
        d.line([(10, y), (W-10, y)], fill=(220, 220, 220), width=2)
        m = load_img(r.market_img_url)
        c = load_img(r.candidate_img_url)
        img.paste(m, (16, y + 30))
        img.paste(c, (356, y + 30))
        d.text((16, y + 6), f"MARKET raw_id={r.market_raw_id} | {r.label_verdict}", fill="black", font=font(16))
        d.text((356, y + 6), f"JST raw_id={r.candidate_raw_id} | {r.candidate_sku_id}", fill="black", font=font(16))
        tx = 700
        d.text((tx, y + 28), "MARKET TITLE:", fill=(80, 80, 180), font=font(16))
        d.multiline_text((tx, y + 52), wrap(r.market_title, 42), fill="black", font=font(16), spacing=4)
        d.text((tx, y + 150), "CANDIDATE NAME:", fill=(180, 80, 80), font=font(16))
        d.multiline_text((tx, y + 174), wrap(r.candidate_name, 42), fill="black", font=font(16), spacing=4)
        d.text((tx, y + 272), f"market_hash={r.market_url_hash[:10]}  candidate_hash={r.candidate_url_hash[:10]}", fill="black", font=font(14))
        d.text((tx, y + 302), f"pair_key={r.pair_key[:70]}", fill=(90, 90, 90), font=font(13))
    img.save(path, quality=92)


def main():
    src = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    desk = pd.read_csv(DESK, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
    conf = src[src.mapping_confirmed == "True"].copy()
    rows = []
    for i, (_, r) in enumerate(conf.iterrows(), 1):
        d = desk.loc[r.pair_key]
        mh = uhash(d.market_img_url)
        ch = uhash(d.own_img_url)
        rows.append({
            "review_id": f"R{i:02d}",
            "priority": "P1" if r.group_key == "0000NQVtJhp5R93V4I-Gs7rqEiaw3HYwGxCTcDxsZ9pWbdI" else "P2",
            "group_key": r.group_key,
            "pair_key": r.pair_key,
            "label_verdict": r.verdict,
            "market_raw_id": r.market_raw_id,
            "candidate_raw_id": r.candidate_raw_id,
            "candidate_sku_id": r.candidate_sku_id,
            "market_title": r.market_title,
            "candidate_name": r.candidate_name,
            "market_url_hash": mh,
            "candidate_url_hash": ch,
            "market_img_url": d.market_img_url,
            "candidate_img_url": d.own_img_url,
            "user_identity_decision": "",
            "user_same_diff_decision": "",
            "user_confidence": "",
            "user_note": "",
        })
    review = pd.DataFrame(rows)
    review.to_csv(OUT / "identity_review_pairs.csv", index=False, encoding="utf-8-sig")

    summary = conf.groupby("group_key").agg(
        confirmed_pairs=("pair_key", "size"),
        same=("verdict", lambda s: (s == "same").sum()),
        diff=("verdict", lambda s: (s == "diff").sum()),
    ).reset_index()
    summary.to_csv(OUT / "identity_review_groups.csv", index=False, encoding="utf-8-sig")

    priority = review[review.priority == "P1"]
    sheet("P1", priority, OUT / "P1_NQVt_identity_review.jpg", "P1 | rank:0000NQVt... | dual-label mapping-confirmed candidate")
    for gk, g in review[review.priority == "P2"].groupby("group_key"):
        short = gk.split(":")[-1][:10]
        sheet("P2", g, OUT / f"P2_{short}_identity_review.jpg", f"P2 | {gk} | mapping-confirmed pairs")
    print(f"review rows: {len(review)}")
    print(review.groupby(["priority", "group_key", "label_verdict"]).size().to_string())
    print(f"output: {OUT}")


if __name__ == "__main__":
    main()

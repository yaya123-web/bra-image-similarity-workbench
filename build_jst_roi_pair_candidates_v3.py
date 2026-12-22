# -*- coding: utf-8 -*-
"""Find JST same-style multi-image and different-style near-neighbor pair candidates."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import server

BASE = Path(__file__).resolve().parent
OLD1 = BASE / "offline_e2a/experiments/jst_roi_pair_candidates_v1/jst_pair_candidates_v1.csv"
OLD2 = BASE / "offline_e2a/experiments/jst_roi_pair_candidates_v3/jst_pair_candidates_v3.csv"
import pandas as _pd
_old1 = _pd.read_csv(OLD1, encoding="utf-8-sig", dtype=str, keep_default_na=False) if OLD1.exists() else _pd.DataFrame(columns=["style_a","style_b"])
_old2 = _pd.read_csv(OLD2, encoding="utf-8-sig", dtype=str, keep_default_na=False) if OLD2.exists() else _pd.DataFrame(columns=["style_a","style_b"])
USED_STYLES = set(_old1.get("style_a", [])) | set(_old1.get("style_b", [])) | set(_old2.get("style_a", [])) | set(_old2.get("style_b", []))
OUT = BASE / "offline_e2a/experiments/jst_roi_pair_candidates_v3"
IMG = OUT / "images"; IMG.mkdir(parents=True, exist_ok=True)
CACHE = BASE / "p2_cache"


def h(u): return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()
def fetch(u):
    p = CACHE / (h(u) + ".img")
    if p.exists() and p.stat().st_size > 100: return p
    try:
        req = Request(quote(u, safe=":/?&=%#+@!$'()*,;~"), headers={"User-Agent":"Mozilla/5.0"})
        with urlopen(req, timeout=20) as r: data = r.read()
        if len(data) > 100: p.write_bytes(data); return p
    except Exception: return None
    return None


def main():
    z = np.load("image_index_dinov3_ft_v4/jst_multi.npz", allow_pickle=True)
    mv = z["vectors"].astype("float32"); mk = z["keys"].tolist()
    mv = mv / (np.linalg.norm(mv, axis=1, keepdims=True) + 1e-9)
    groups = {}
    for i, (style, url) in enumerate(mk): groups.setdefault(str(style), []).append((i, url))
    same_pool = []
    for style, arr in groups.items():
        if len(arr) < 2 or len(arr) > 4: continue
        for a in range(len(arr)):
            for b in range(a+1, len(arr)):
                ia, ua = arr[a]; ib, ub = arr[b]
                if ua == ub: continue
                sim = float(mv[ia] @ mv[ib])
                same_pool.append({"style_a": style, "style_b": style, "image_a": ua, "image_b": ub, "cos": sim})
    same_pool = [x for x in same_pool if x["style_a"] not in USED_STYLES]
    same_pool = sorted(same_pool, key=lambda x: x["cos"], reverse=True)
    same_pool = [x for x in same_pool if 0.80 <= x["cos"] < 0.995 and not any(w in x["style_a"] for w in ["套", "内裤", "袜", "礼盒", "裤"])]
    same = []; seen_style = set(); seen_img = set()
    for x in same_pool:
        key = (x["image_a"], x["image_b"]) if x["image_a"] <= x["image_b"] else (x["image_b"], x["image_a"])
        if x["style_a"] in seen_style or key in seen_img: continue
        same.append(x); seen_style.add(x["style_a"]); seen_img.add(key)
        if len(same) >= 8: break

    idx = server.load_index(); keys = idx["keys"]; V = idx["vectors"].astype("float32")
    jpos = [i for i,k in enumerate(keys) if k.get("source_type") == "jst"]
    J = V[jpos]; J = J / (np.linalg.norm(J, axis=1, keepdims=True) + 1e-9)
    styles = [str(keys[i].get("style_code") or keys[i].get("source_key") or "") for i in jpos]
    diff_pool = []
    # Batch nearest neighbors, exclude same style
    for start in range(0, len(J), 512):
        sims = J[start:start+512] @ J.T
        for r in range(sims.shape[0]):
            row = sims[r]; gi = start + r
            cand = np.argsort(-row)[:30]
            for j in cand:
                if j == gi or styles[gi] == styles[j]: continue
                if row[j] < 0.72: break
                if gi < j:
                    i1 = jpos[gi]; i2 = jpos[j]
                    diff_pool.append({"style_a": styles[gi], "style_b": styles[j], "image_a": keys[i1].get("img_url"), "image_b": keys[i2].get("img_url"), "cos": float(row[j])})
                break
    # choose 12 diverse diff pairs: spread across [0.72, 0.93]
    import re
    def core(s):
        t = server.clean_style_code(str(s))
        t = re.sub(r"[^A-Za-z0-9]", "", t).upper()
        t = re.sub(r"^(GJN|MRN|LSN|ODF|GJ|MR|LS|OB|MF)", "", t)
        return t

    diff_pool = sorted(diff_pool, key=lambda x: x["cos"], reverse=True)
    diff = []; used_styles = set(); seen_img = set()
    for x in diff_pool:
        if not (0.80 <= x["cos"] <= 0.95): continue
        if any(w in (x["style_a"] + " " + x["style_b"]) for w in ["套", "内裤", "袜", "裤", "文胸+"]): continue
        if x["style_a"] in USED_STYLES or x["style_b"] in USED_STYLES: continue
        if not core(x["style_a"]) or core(x["style_a"]) == core(x["style_b"]): continue
        if x["image_a"] == x["image_b"]: continue
        key = (x["image_a"], x["image_b"]) if x["image_a"] <= x["image_b"] else (x["image_b"], x["image_a"])
        if key in seen_img: continue
        if x["style_a"] in used_styles or x["style_b"] in used_styles: continue
        diff.append(x); used_styles |= {x["style_a"], x["style_b"]}; seen_img.add(key)
        if len(diff) >= 28: break
    rows = []
    for i, x in enumerate(same + diff, 1):
        lab = "same" if i <= len(same) else "diff_candidate"
        rows.append({"candidate_id": f"J3_{i:02d}", "proposed_label": lab, **x})
    df = pd.DataFrame(rows); df.to_csv(OUT / "jst_pair_candidates_v3.csv", index=False, encoding="utf-8-sig")
    # save images
    for _, r in df.iterrows():
        for side in ("a", "b"):
            p = fetch(r[f"image_{side}"])
            if p and p.exists():
                try:
                    im = Image.open(p).convert("RGB"); im.thumbnail((800,800), Image.Resampling.LANCZOS); im.save(IMG / f"{r.candidate_id}_{side}.jpg", quality=88)
                except Exception: pass
    # contact sheet
    try: font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 14)
    except Exception: font = ImageFont.load_default()
    W=1240; H=420*6; sheet=Image.new("RGB",(W,H),"white"); dr=ImageDraw.Draw(sheet)
    dr.text((10,5),"JST pair candidates: first 12 same-style multi-image, next 12 different-style near neighbors",fill="black",font=font)
    for i, r in df.iterrows():
        col=i%3; row=i//3; x=col*410; y=35+row*420
        dr.text((x+4,y),f"{r.candidate_id} {r.proposed_label} cos={r.cos:.3f}",fill="black",font=font)
        for k,side in enumerate(["a","b"]):
            p=IMG/f"{r.candidate_id}_{side}.jpg"
            if p.exists():
                im=Image.open(p); im.thumbnail((200,300)); sheet.paste(im,(x+5+k*205,y+55))
            dr.text((x+5+k*205,y+30),side.upper(),fill="blue" if k==0 else "red",font=font)
    sheet.save(OUT / "jst_pair_candidates_v3.jpg", quality=90)
    print("same",len(same),"diff",len(diff),"wrote",OUT)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Draw G0019 ROI candidates on original images for visual acceptance."""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
P = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_coverage_v1"
OUT = P / "roi_overlay"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"
COLORS = {
    "product": "magenta", "cup": "red", "neckline": "yellow",
    "strap": "lime", "underband": "cyan",
}

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

def parse(v):
    return [int(x) for x in str(v).split(",")]

def overlay(iid, ep, roi):
    im = Image.open(ep.original_path).convert("RGB")
    maxside = 1000
    scale = min(maxside / im.width, maxside / im.height, 1.0)
    disp = im.resize((int(im.width*scale), int(im.height*scale)), Image.Resampling.LANCZOS)
    bar = 52
    canvas = Image.new("RGB", (disp.width, disp.height+bar), "white")
    canvas.paste(disp, (0, bar))
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), f"{iid} | {ep.side} | {ep.verdict} | asset {ep.image_asset_hash[:10]}", fill="black", font=font(20))
    for _, r in roi.iterrows():
        x1,y1,x2,y2 = parse(r.bbox_norm_0_1000)
        px = [int(x1/1000*disp.width), int(y1/1000*disp.height), int(x2/1000*disp.width), int(y2/1000*disp.height)]
        col = COLORS.get(r.box_name, "red")
        d.rectangle([px[0], px[1]+bar, px[2], px[3]+bar], outline=col, width=4)
        d.text((px[0], max(bar, px[1]+bar-22)), r.box_name, fill=col, font=font(16))
    canvas.save(OUT / f"{iid}_roi_overlay.jpg", quality=92)

def main():
    ep = pd.read_csv(P / "endpoint_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    roi = pd.read_csv(P / "roi_candidates.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for _, r in ep.iterrows():
        overlay(r.image_id, r, roi[roi.image_id == r.image_id])
    print("overlays", len(ep))

if __name__ == "__main__":
    main()

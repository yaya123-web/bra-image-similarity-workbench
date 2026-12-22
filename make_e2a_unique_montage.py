# -*- coding: utf-8 -*-
"""Create labeled contact sheets for the 27 unique E2-A image assets."""
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/reports"
CSV = BASE / "offline_e2a/labels/unique_image_assets.csv"
FONT_CANDIDATES = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]


def font(size):
    for fp in FONT_CANDIDATES:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def wrap(text, width, f):
    lines, cur = [], ""
    for ch in text:
        if cur and f.getlength(cur + ch) > width:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def main():
    df = pd.read_csv(CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    f1, f2 = font(18), font(22)
    tile_w, tile_h, label_h = 320, 320, 92
    cols, rows = 3, 3
    per = cols * rows
    sheet_w = cols * tile_w + (cols + 1) * 16
    sheet_h = rows * (tile_h + label_h) + (rows + 1) * 16
    for si, start in enumerate(range(0, len(df), per), 1):
        chunk = df.iloc[start:start + per]
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        d = ImageDraw.Draw(sheet)
        for j, (_, r) in enumerate(chunk.iterrows()):
            x = 16 + (j % cols) * (tile_w + 16)
            y = 16 + (j // cols) * (tile_h + label_h + 16)
            im = Image.open(r["original_path"]).convert("RGB")
            th = ImageOps.contain(im, (tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (tile_w, tile_h), "white")
            canvas.paste(th, ((tile_w - th.width) // 2, (tile_h - th.height) // 2))
            sheet.paste(canvas, (x, y))
            head = f"{r['image_id']}  {r['asset_reuse_group'] or '-'}"
            d.text((x, y + tile_h + 4), head, fill="black", font=f2)
            roles = wrap(r["roles"], tile_w - 4, f1)
            d.multiline_text((x, y + tile_h + 30), roles, fill="#333333", font=f1, spacing=2)
        p = OUT / f"unique_images_sheet_{si}.jpg"
        sheet.save(p, quality=90)
        print("wrote", p)


if __name__ == "__main__":
    main()

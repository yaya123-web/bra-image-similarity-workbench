# -*- coding: utf-8 -*-
"""
从探针结果里系统性地收「市场正例」：同一商品、两种字节不同的有效主图。

三类候选来源（全部来自市场侧，不含自己店铺）：
  A. 竞店  同一 item_id 出现过多个图片主干
  B. 竞店  同店 + 同标题、多个 item_id（同款多链接）
  C. 生意参谋 同店 + 同标题、多个 item_id

每张图必须过闸门（最小边>=100、像素方差>12，排除 2x2 透明占位图），
同组内 md5 必须互不相同；只有留下 >=2 张的组才算一个正例组。
"""
import io
import json
import re
import sys
import urllib.request
from hashlib import md5
from pathlib import Path

import pymysql
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "calibration" / "market_positive3"
OUT.mkdir(parents=True, exist_ok=True)

UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.taobao.com/",
}
KEY = re.compile(r"(O1CN[0-9A-Za-z]+)")


def img_key(url: str) -> str:
    m = KEY.search(url or "")
    return m.group(1) if m else (url or "")


def valid_image(data: bytes):
    h = md5(data).hexdigest()
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:
        return False, 0, 0, h, f"decode:{type(e).__name__}"
    w, hh = im.size
    if min(w, hh) < 100:
        return False, w, hh, h, f"too_small:{w}x{hh}"
    g = im.convert("L").resize((32, 32))
    px = list(g.getdata())
    mean = sum(px) / len(px)
    var = sum((p - mean) ** 2 for p in px) / len(px)
    if var < 12:
        return False, w, hh, h, f"flat:{var:.1f}"
    return True, w, hh, h, "ok"


def fetch(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def collect_groups():
    d = json.loads((ROOT / "probe_positive.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mysql"]
    conn = pymysql.connect(
        host=cfg["host"], port=int(cfg.get("port", 3306)),
        user=cfg["user"], password=cfg["password"],
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=10, read_timeout=180,
    )
    groups = []
    with conn.cursor() as cur:
        # A
        for r in d["comp_same_item_diff_image"]:
            if not ("文胸" in r["title"]):
                continue
            cur.execute(
                """SELECT item_id, img_url, price, sales_num, stat_date
                   FROM yingd.tb_comp_shop_goods WHERE item_id=%s""",
                (r["item_id"],),
            )
            seen, items = set(), []
            for x in cur.fetchall():
                k = img_key(x["img_url"])
                if k and k not in seen:
                    seen.add(k)
                    items.append({
                        "item_id": str(x["item_id"]), "img_url": x["img_url"],
                        "price": str(x["price"]) if x["price"] is not None else None,
                        "sales_num": str(x["sales_num"]) if x["sales_num"] is not None else None,
                        "stat_date": str(x["stat_date"]),
                    })
            groups.append({"kind": "A", "source": "竞店", "shop": r["shop_name"],
                           "title": r["title"], "items": items,
                           "hint": "同一 item_id 的两种主图"})

        # B
        for r in d["comp_same_shop_title_diff_image"]:
            if "文胸" not in r["title"]:
                continue
            groups.append({"kind": "B", "source": "竞店", "shop": r["shop_name"],
                           "title": r["title"],
                           "items": [{
                               "item_id": str(x["item_id"]), "img_url": x["img_url"],
                               "price": str(x["price"]) if x["price"] is not None else None,
                               "sales_num": str(x["sales_num"]) if x["sales_num"] is not None else None,
                               "stat_date": str(x["stat_date"]),
                           } for x in r["items"]],
                           "hint": "同店同标题的不同链接"})

        # C
        for r in d["rank_same_shop_title_diff_image"]:
            if "文胸" not in r["title"]:
                continue
            groups.append({"kind": "C", "source": "生意参谋", "shop": r["shop_name"],
                           "title": r["title"],
                           "items": [{
                               "item_id": str(x["item_id"]), "img_url": x["img_url"],
                               "pay_buyers": str(x.get("pay_buyers")),
                               "stat_date": str(x["stat_date"]),
                           } for x in r["items"]],
                           "hint": "生意参谋同店同标题的不同链接"})
    conn.close()
    return groups


def main():
    groups = collect_groups()
    print(f"候选组 {len(groups)}（A={sum(1 for g in groups if g['kind']=='A')} "
          f"B={sum(1 for g in groups if g['kind']=='B')} "
          f"C={sum(1 for g in groups if g['kind']=='C')}）")

    rows, hit = [], 0
    for g in groups:
        keep = []
        for it in g["items"][:3]:
            try:
                data = fetch(it["img_url"])
            except Exception:
                continue
            ok, w, h, dig, why = valid_image(data)
            if not ok:
                continue
            if any(k["md5"] == dig for k in keep):
                continue
            hit += 1
            fn = f"q_{hit:02d}.jpg"
            (OUT / fn).write_bytes(data)
            keep.append({"md5": dig, "w": w, "h": h})
            rows.append({
                "kind": g["kind"], "source": g["source"], "shop": g["shop"],
                "title": g["title"], "item_id": it["item_id"],
                "img_url": it["img_url"], "price": it.get("price"),
                "sales_num": it.get("sales_num"), "pay_buyers": it.get("pay_buyers"),
                "stat_date": it.get("stat_date"),
                "hint": g["hint"], "local": fn, "w": w, "h": h,
            })
        g["kept"] = len(keep)

    usable = [g for g in groups if g["kept"] >= 2]
    print(f"\n可用正例组（有效图 >=2）：{len(usable)}")
    for g in usable:
        print(f"  [{g['kind']}] {g['source']} {g['shop']}  {g['kept']} 张  {g['title'][:30]}")

    (OUT / "candidates.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "usable_groups.json").write_text(
        json.dumps([{k: v for k, v in g.items() if k != "items"} for g in usable],
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n图片 {len(rows)} 张 -> {OUT}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""建立「我店款 → 聚水潭款号」映射

运营原话：「我店里在做的款在聚水潭是能找到款号的」

先否定掉两条错路（都实测过）
------------------------------
1. 款号整串硬匹配：我店 c_outer_id 与聚水潭 i_id 是两套编码，1,693 个款号只命中 1 个。
2. 品牌 + 图分近邻：品牌一致性作为判据的 AUC = 0.5014（同品牌 0.7949 / 跨品牌 0.7947），
   完全无区分度 —— 因为文胸白牌换标是常态，不同品牌常常卖同一件货。

真正可行的桥
------------
把款号切成字母数字段后，聚水潭 i_id 的前缀段常常就是我店款号：
    聚水潭 OB5DYT0396细肩带产品明细1件裸货价…   ←  我店 OB5DYT0396
    聚水潭 LS3072迪雅特产品明细1件裸货价…       ←  我店 LS-DYT-LS3072-ZHQ
    聚水潭 OB5ZH0445                            ←  我店 OB5ZH0445
判据：token 精确相等 + 同品牌 + token 长度 ≥5（防 831 这种数字巧合）。

实测精度 100%（19 对人工核对全是同一货源），覆盖率 1.0%（17/1693 个款号）。
覆盖率低是客观事实：我店 9,951 个文胸商品里只有 2,762 个填了 c_outer_id（27.8%）。
所以这张表「有就显示，没有留空」，绝不拿图分去硬猜款号 —— 猜错会让运营照错误的货下单。
"""
from __future__ import annotations

import re
import sys
from datetime import datetime

import pymysql
import yaml

OWNER_ID = "u_local"

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
my = cfg["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4", autocommit=True,
                       cursorclass=pymysql.cursors.DictCursor)

BRAND_OF_SHOP = {
    "浪莎集团旗舰": "浪莎", "miiow猫人官方旗舰店": "猫人", "猫人红辣椒专卖店": "猫人",
    "欧迪芬官方旗舰店": "欧迪芬", "古今旗舰": "古今", "南极人休闲旗舰店": "南极人",
}

TOKEN = re.compile(r"[A-Z0-9]+")
CODE = re.compile(r"^[A-Z0-9][A-Z0-9\-_.#]*")


def clean_code(s: str) -> str:
    """聚水潭 i_id 截成纯款号：'OB5DYT0396宽肩带产品明细1件…' → 'OB5DYT0396'"""
    s = str(s or "").strip().upper()
    m = CODE.match(s)
    return (m.group(0).rstrip("-_. ") if m else s).strip()


def tokens(s: str) -> list[str]:
    """切成字母数字段：'LS-DYT-LS3072-ZHQ-7.8' → ['LS','DYT','LS3072','ZHQ','7','8']"""
    s = re.sub(r"[-_]?ZHQ.*$", "", str(s or "").upper(), flags=re.I)
    return TOKEN.findall(s)


DDL = """
CREATE TABLE IF NOT EXISTS `yingd`.`selection_own_style_map` (
  `id` BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  `owner_id` VARCHAR(64) NOT NULL,
  `own_source_key` VARCHAR(191) NOT NULL,
  `own_style_code` VARCHAR(191) NULL,
  `own_title` VARCHAR(500) NULL,
  `own_img_url` VARCHAR(1000) NULL,
  `own_shop_name` VARCHAR(128) NULL,
  `jst_style_code` VARCHAR(128) NOT NULL,
  `jst_raw_code` VARCHAR(255) NULL,
  `jst_name` VARCHAR(255) NULL,
  `jst_brand` VARCHAR(64) NULL,
  `jst_img_url` VARCHAR(1000) NULL,
  `match_by` VARCHAR(16) NOT NULL,
  `match_token` VARCHAR(64) NULL,
  `updated_at` DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_owner_own_jst` (`owner_id`,`own_source_key`,`jst_style_code`),
  KEY `idx_owner_own` (`owner_id`,`own_source_key`),
  KEY `idx_owner_jst` (`owner_id`,`jst_style_code`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='我店款 → 聚水潭款号映射'
"""


def main():
    with conn.cursor() as cur:
        cur.execute(DDL)
        print("[1/4] 表已就绪 yingd.selection_own_style_map")

        cur.execute("""SELECT product_id, MAX(c_seller_nick) shop, MAX(c_title) title,
                              MAX(c_pic_url) pic, MAX(c_outer_id) outer_id
                       FROM bi_tmp.ods_bi_product_full_di
                       WHERE c_cid_name LIKE %s
                         AND dt=(SELECT MAX(dt) FROM bi_tmp.ods_bi_product_full_di)
                         AND c_outer_id IS NOT NULL AND TRIM(c_outer_id)<>''
                       GROUP BY product_id""", ("%文胸%",))
        own = cur.fetchall()

        cur.execute("""SELECT UPPER(TRIM(i_id)) iid, MAX(brand) brand, MAX(name) nm, MAX(pic) pic
                       FROM wanpan.jst_dwd_mall_item
                       WHERE remark LIKE %s AND i_id IS NOT NULL AND i_id NOT LIKE '下架%%'
                       GROUP BY iid""", ("%文胸%",))
        jst = cur.fetchall()
    print(f"[2/4] 我店有款号的文胸商品 {len(own)} 条，聚水潭文胸款 {len(jst)} 个")

    jst_by_tok: dict[str, list] = {}
    for r in jst:
        for tk in tokens(r["iid"]):
            if len(tk) >= 5:
                jst_by_tok.setdefault(tk, []).append(r)

    rows, hit_own, seen = [], set(), set()
    for r in own:
        brand = BRAND_OF_SHOP.get(r["shop"] or "", "")
        if not brand:
            continue
        for tk in tokens(r["outer_id"] or ""):
            if len(tk) < 5:
                continue
            for j in jst_by_tok.get(tk, []):
                if j["brand"] != brand:
                    continue
                code = clean_code(j["iid"])
                key = (r["product_id"], code)
                if key in seen:
                    continue
                seen.add(key)
                rows.append((
                    OWNER_ID, r["product_id"], str(r["outer_id"]).strip(), r["title"],
                    r["pic"], r["shop"], code, j["iid"], j["nm"],
                    j["brand"], j["pic"], "token", tk,
                ))
                hit_own.add(r["product_id"])

    print(f"[3/4] token 匹配得到 {len(rows)} 条，覆盖我店款 {len(hit_own)} 个")

    with conn.cursor() as cur:
        cur.execute("DELETE FROM yingd.selection_own_style_map WHERE owner_id=%s", (OWNER_ID,))
        if rows:
            cur.executemany(
                """INSERT INTO yingd.selection_own_style_map
                   (owner_id, own_source_key, own_style_code, own_title, own_img_url, own_shop_name,
                    jst_style_code, jst_raw_code, jst_name, jst_brand, jst_img_url, match_by, match_token)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", rows)
    print(f"[4/4] 已写入 {len(rows)} 条（owner_id={OWNER_ID}）")

    print("\n--- 映射样例（人工核对是不是同一货源）---")
    for x in rows[:20]:
        print(f"  {x[12]:<10} {x[2]:<24} ↔ {x[6]:<16} {x[5]}")


if __name__ == "__main__":
    main()

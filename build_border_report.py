# -*- coding: utf-8 -*-
"""生成「边界模糊 · 待决断」清单（2026-12-16）。

读最新一次扫描的机会点，按三条规则挑出边界样本：
  A 竞店×我店 模糊：own_best_score ∈ [0.72, 0.84]（同款线 0.78 两侧）
  B 竞店×聚水潭 模糊：jst_best_score ∈ [0.72, 0.78]（jst_min 0.75 两侧）
  C 人工判「不同款」但分数 ≥0.85（可能被旧口径压住的高分同款）
输出 HTML（带整条商品链接和候选图）+ CSV。
"""
import csv
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pymysql  # noqa: E402
import server as S  # noqa: E402

BASE = Path(__file__).resolve().parent
my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)

with conn.cursor() as cur:
    cur.execute("SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1")
    run = cur.fetchone()["run_id"]
    cur.execute("""SELECT market_source_type st, market_source_key sk, market_title, market_item_url,
                          market_img_url, market_shop_name, market_price, market_sales_raw,
                          own_best_score, own_top_json, jst_best_score, jst_top_json, opportunity_type
                   FROM yingd.selection_opportunities WHERE run_id=%s""", (run,))
    rows = cur.fetchall()
    cur.execute("SELECT source_type, source_key, verdict FROM yingd.selection_opportunity_verdicts")
    verdicts = {(r["source_type"], str(r["source_key"])): r["verdict"] for r in cur.fetchall()}
conn.close()

print("run", run, "行数", len(rows))


def j(v):
    try:
        return json.loads(v) if v else []
    except Exception:
        return []


for r in rows:
    r["own_top"] = j(r.get("own_top_json"))
    r["jst_top"] = j(r.get("jst_top_json"))
    r["own_s"] = float(r.get("own_best_score") or 0)
    r["jst_s"] = float(r.get("jst_best_score") or 0)
    r["verdict"] = verdicts.get((r["st"], str(r["sk"])))

A = sorted([r for r in rows if 0.72 <= r["own_s"] <= 0.84], key=lambda x: abs(x["own_s"] - 0.78))
B = sorted([r for r in rows if 0.72 <= r["jst_s"] <= 0.78], key=lambda x: abs(x["jst_s"] - 0.75))
C = sorted([r for r in rows if r["verdict"] == "diff" and max(r["own_s"], r["jst_s"]) >= 0.85],
           key=lambda x: -max(x["own_s"], x["jst_s"]))
print("A", len(A), "B", len(B), "C", len(C))


def esc(x):
    return html.escape(str(x or ""), quote=True)


def card(r, mode):
    link = r.get("market_item_url") or ""
    own = r["own_top"][0] if r["own_top"] else None
    jst = r["jst_top"][0] if r["jst_top"] else None
    parts = [f'<div class="row">',
             f'<div class="mk"><img loading="lazy" referrerpolicy="no-referrer" src="{esc(r.get("market_img_url"))}" alt="">'
             f'<div class="t"><b>{esc(r.get("market_title") or "")[:46]}</b>'
             f'<div class="m">{esc(r.get("market_shop_name") or "")} · 我店 {r["own_s"]:.3f} · 聚水潭 {r["jst_s"]:.3f} · {esc(r.get("opportunity_type"))}'
             + (f' · 人工判定 <em>{esc(r["verdict"])}</em>' if r.get("verdict") else "") + '</div>'
             f'<div class="m"><a href="{esc(link)}" target="_blank" rel="noopener">{esc(link)}</a></div></div></div>']
    if mode == "own" or mode == "c":
        if own:
            parts.append(f'<div class="cand"><img loading="lazy" referrerpolicy="no-referrer" src="{esc(own.get("img_url"))}" alt="">'
                         f'<div class="t"><b>我店最像 {float(own.get("score", 0)):.3f}</b><div class="m">{esc(own.get("title") or "")[:40]}</div></div></div>')
    if mode == "jst" or mode == "c":
        if jst:
            parts.append(f'<div class="cand"><img loading="lazy" referrerpolicy="no-referrer" src="{esc(jst.get("img_url"))}" alt="">'
                         f'<div class="t"><b>聚水潭最像 {float(jst.get("score", 0)):.3f}</b><div class="m">{esc(jst.get("style_code") or "")[:40]}</div></div></div>')
    parts.append('</div>')
    return "".join(parts)


CSS = """
body{margin:0;padding:22px;background:#0f1216;color:#e8eaed;font-family:-apple-system,"Microsoft YaHei",sans-serif}
h1{font-size:18px;margin:0 0 6px}
h2{font-size:15px;margin:26px 0 6px;color:#7cc4ff}
.sub{color:#8b93a1;font-size:12.5px;margin-bottom:6px}
.row{display:flex;gap:12px;align-items:flex-start;background:#181c22;border:1px solid #2a2f38;border-radius:10px;padding:10px;margin:8px 0}
.row img{width:70px;height:70px;object-fit:cover;border-radius:8px;background:#222;flex:none}
.mk,.cand{display:flex;gap:8px;min-width:0}
.mk{flex:1.4}.cand{flex:1}
.t{min-width:0;font-size:12.5px;line-height:1.55}.t b{font-weight:600}.m{color:#8b93a1;font-size:11.5px;word-break:break-all}
a{color:#7cc4ff}.cand b{color:#9fe0a0}
"""

parts = [f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>边界模糊 · 待决断</title><style>{CSS}</style></head><body>',
         f'<h1>边界模糊 · 待决断（run {esc(run)}）</h1>',
         '<div class="sub">A 竞店×我店 0.72–0.84（同款线 0.78 两侧）· B 竞店×聚水潭 0.72–0.78（jst_min 0.75 两侧）· C 人工判「不同款」但分≥0.85。<br>每行含市场款完整链接；点开可核对。</div>']
for title, data, mode in (
        ("A · 竞店 × 我店：分在 0.72–0.84，最靠近同款线 0.78（按离 0.78 的距离排序）", A, "own"),
        ("B · 竞店 × 聚水潭：分在 0.72–0.78，最靠近门槛 0.75", B, "jst"),
        ("C · 人工判了「不同款」但分数 ≥0.85（旧口径可能误判）", C, "c")):
    parts.append(f"<h2>{esc(title)}（{len(data)} 条）</h2>")
    parts.extend(card(r, mode) for r in data)
parts.append("</body></html>")
(BASE / "边界待决断_20261216.html").write_text("".join(parts), encoding="utf-8")

with open(BASE / "边界待决断_20261216.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["分组", "档位", "我店分", "聚水潭分", "人工判定", "市场标题", "竞店", "我店最像", "聚水潭最像", "完整链接"])
    for tag, data in (("A_竞店x我店模糊", A), ("B_竞店x聚水潭模糊", B), ("C_人工diff但高分", C)):
        for r in data:
            w.writerow([tag, r.get("opportunity_type"), r["own_s"], r["jst_s"], r.get("verdict") or "",
                        (r.get("market_title") or "")[:80], r.get("market_shop_name") or "",
                        (r["own_top"][0].get("title") or "")[:50] if r["own_top"] else "",
                        (r["jst_top"][0].get("style_code") or "")[:50] if r["jst_top"] else "",
                        r.get("market_item_url") or ""])
print("written html + csv")

# -*- coding: utf-8 -*-
"""把我店栏改成：5张图 上3下2 网格，删掉 Top1 的文字块。幂等。"""
from pathlib import Path
p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "OWN_GRID_SIMPLIFIED" in s:
    print("已改过"); raise SystemExit(0)

start = s.index('              <div class="opp-item hero-eq">')
end_marker = '''                })()}
              </div>
            </div>
            <div class="opp-col">'''
end = s.index(end_marker, start) + len('''                })()}
              </div>''')

NEW = '''              <!-- OWN_GRID_SIMPLIFIED 我店最像候选：5张图上3下2，无文字块；分数贴在图上 -->
              <div class="own-grid">
                ${r.match_level === "none"
                  ? `<div class="nmatch" style="grid-column:1/-1">
                       <div class="nm-t">我店没有相近的款</div>
                       <div class="nm-s">${nf((d.pools||{}).ods || 0)} 款里最像的也只有 ${pct(r.own_best_score)}，低于 ${pct((d.thresholds||{}).similar_threshold || 0.80)}。完全空白，可以放心跟</div>
                     </div>`
                  : [ {img:r.own_best_img_url, score:r.own_best_score, title:r.own_best_title, first:true},
                      ...(r.own_top_json || []).slice(1, 5).map(x=>({img:x.img_url, score:x.score, title:x.title})) ]
                      .map(x=>`<div class="og-item${x.first?' first':''}">
                        <img loading="lazy" referrerpolicy="no-referrer" src="${esc(x.img || PLACEHOLDER)}"
                             onerror="this.src='${PLACEHOLDER}'" alt="">
                        <b>${pct(x.score)}</b>
                      </div>`).join("")}
              </div>
            </div>'''

s = s[:start] + NEW + s[end:]
p.write_text(s, encoding="utf-8")
print("我店栏已改为上3下2图片网格")

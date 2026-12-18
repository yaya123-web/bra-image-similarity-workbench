# -*- coding: utf-8 -*-
"""一次性脚本：插入批量校准视图（幂等）。"""
from pathlib import Path
p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "function viewBatchCalib(" in s:
    print("已存在，跳过")
    raise SystemExit(0)

UI = r'''
/* ============ 批量校准：109条有图未判定的老样本 ============
   按分数降序逐条判，键盘 ← 不同款 / → 同款 / 空格 跳过。
   判完立刻进入 summary 重定阈值。 */
async function viewBatchCalib(){
  const st = S.batchCalib || (S.batchCalib = { idx:0, items:null, judged:0, pending:0, done:0 });
  if (!st.items) {
    try {
      const d = await api("/calib/pending?limit=200");
      st.items = d.items || []; st.judged = d.judged || 0; st.pending = d.pending || 0;
    } catch(e){ st.items = []; toast(e.message, true); }
  }
  const items = st.items;
  const cur = items[st.idx];
  const pctDone = items.length ? Math.round(st.idx / items.length * 100) : 100;

  $("#app").innerHTML = `
    <div class="bar">
      <div style="font-size:15px;font-weight:680">批量校准 · 定阈值</div>
      <span class="chip" style="height:34px">已判 ${nf(st.judged)} · 待判 ${nf(st.pending)} · 本轮 ${nf(items.length)} 条</span>
      <div class="spacer"></div>
      <button class="btn" id="bcBack">← 返回工具区</button>
    </div>
    <div class="card pad" style="margin-bottom:12px">
      <div style="height:6px;background:var(--accent-soft);border-radius:3px;overflow:hidden">
        <div style="height:100%;width:${pctDone}%;background:var(--accent);transition:width .2s"></div>
      </div>
      <div style="font-size:11.5px;color:var(--ink-3);margin-top:6px">
        第 ${st.idx+1} / ${items.length} 条 · 已完成 ${pctDone}%
        &nbsp;·&nbsp; 快捷键：<b>←</b> 不同款 &nbsp; <b>→</b> 同款 &nbsp; <b>空格</b> 跳过
      </div>
    </div>
    ${!cur ? `<div class="card empty">${I.check}<b>这一批判完了</b>
      <div>判定结果会自动进入阈值校准汇总，下次扫描就用新阈值。</div>
      <button class="btn primary" id="bcSummary">看校准汇总</button></div>`
    : `<div class="card pad">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px">
        <div style="font-size:13px;color:var(--ink-2)">相似分 <b style="font-size:19px">${pct(cur.score)}</b>
          <span style="color:var(--ink-3);font-size:11px">（当前模型实时分）</span></div>
        <div style="display:flex;gap:8px">
          <button class="btn" id="bcDiff" title="不是同一个款，快捷键 ←">← 不同款</button>
          <button class="btn primary" id="bcSame" title="是同一个款，快捷键 →">同款 →</button>
          <button class="btn ghost" id="bcSkip" title="先跳过，稍后再判">跳过</button>
        </div>
      </div>
      <div class="calib-pair">
        <div>
          <div class="cl">市场在卖的款</div>
          <img loading="lazy" referrerpolicy="no-referrer" src="${esc(cur.market_img_url || PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" alt="">
          <div class="t" style="font-size:12px;margin-top:6px">${esc(cur.market_title || "")}</div>
          <div class="t" style="font-size:11px;color:var(--ink-3)">${esc(cur.market_shop_name || "")}</div>
        </div>
        <div>
          <div class="cl">我店已上架款</div>
          <img loading="lazy" referrerpolicy="no-referrer" src="${esc(cur.own_img_url || PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" alt="">
          <div class="t" style="font-size:12px;margin-top:6px">${esc(cur.own_title || "")}</div>
        </div>
      </div>
      <div style="font-size:11.5px;color:var(--ink-3);margin-top:12px;line-height:1.5">
        判断口径：同一个款 = 同款（常见：同一件货换了模特图/平铺图/营销文案）。
        只是风格像、杯型不同、肩带不同 = 不同款。
      </div>
    </div>`}
  `;

  $("#bcBack").onclick = () => { S.toolsSub = "calib"; render(); };
  if ($("#bcSummary")) $("#bcSummary").onclick = () => { S.toolsSub = "calib"; render(); };

  const judge = async (v) => {
    if (!cur) return;
    if (v === "") {  // 跳过：只移到下一条
      st.idx++; render(); return;
    }
    try {
      await api("/calib/judge", { method:"POST",
        body: JSON.stringify({ pair_key: cur.pk || cur.pair_key, verdict: v }) });
      st.idx++; st.judged++; st.pending = Math.max(0, st.pending - 1);
      render();
      if (st.idx >= items.length) toast("本轮判完！校准汇总已更新");
    } catch(e){ toast(e.message, true); }
  };
  if ($("#bcSame")) $("#bcSame").onclick = () => judge("same");
  if ($("#bcDiff")) $("#bcDiff").onclick = () => judge("diff");
  if ($("#bcSkip")) $("#bcSkip").onclick = () => judge("");

  // 键盘快捷键（绑定一次，切走视图时解绑）
  document.onkeydown = (e) => {
    if (S.view !== "tools" || S.toolsSub !== "batch") { document.onkeydown = null; return; }
    if (e.key === "ArrowRight") { e.preventDefault(); judge("same"); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); judge("diff"); }
    else if (e.key === " ") { e.preventDefault(); judge(""); }
  };
}

'''
anchor = "async function viewTools(){"
if anchor not in s:
    raise SystemExit("找不到 viewTools 锚点")
s = s.replace(anchor, UI + anchor, 1)

# 加子标签
s = s.replace(
    '<button data-ts="calib" class="${sub==="calib"?"on":""}" title="我抽样、你判定，判定用来反推阈值">校准（开发期）</button>',
    '<button data-ts="calib" class="${sub==="calib"?"on":""}" title="我抽样、你判定，判定用来反推阈值">校准（开发期）</button>\n        <button data-ts="batch" class="${sub==="batch"?"on":""}" title="109条有图未判定的样本，批量判完立刻重定阈值">批量校准</button>', 1)

# 改 viewTools 的分发
s = s.replace(
    '''  if (sub === "shop") {
    if (!S.shopGap || !S.shopGap.run_id) {''',
    '''  if (sub === "batch") { await viewBatchCalib(); return; }
  if (sub === "shop") {
    if (!S.shopGap || !S.shopGap.run_id) {''', 1)

p.write_text(s, encoding="utf-8")
print("批量校准 UI 已插入")

# -*- coding: utf-8 -*-
"""一次性脚本：插入 viewDiff / viewTools 两个视图函数（幂等）。"""
from pathlib import Path

p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "function viewDiff(" in s:
    print("视图已存在，跳过")
    raise SystemExit(0)

VIEWS = r'''
/* ============================ 视图：生意参谋差异池 ============================
   独立模块：每期新上榜的款（上期没有、本期有），已剔除支付买家数 1-6 的噪音。
   注意 item_id 每期加密串会变，后端用标题归一化识别同一商品。 */
async function viewDiff(){
  const f = S.diffF || (S.diffF = { date:"", status:"", sort:"pay_desc", page:1 });
  const q = new URLSearchParams({ page:f.page, page_size:20, sort:f.sort });
  if (f.date) q.set("cur_date", f.date);
  if (f.status) q.set("status", f.status);
  const d = await api("/rank-diff?" + q.toString());
  $("#app").innerHTML = `
    <div class="bar">
      <button class="btn primary" id="dSnap">${I.refresh}抓取本期差异</button>
      <span class="chip" style="height:34px" title="生意参谋每期抓类目Top300，item_id每期加密会变，系统用标题归一化识别同一商品">标题归一化比对 · 剔除买家数1-6噪音</span>
      <div class="spacer"></div>
      <div class="field"><span>统计日</span><select id="dDate">
        <option value=""${!f.date?" selected":""}>全部 (${(d.dates||[]).length}期)</option>
        ${(d.dates||[]).map(x=>`<option value="${esc(x)}"${f.date===x?" selected":""}>${esc(x)}</option>`).join("")}
      </select></div>
      <div class="field"><span>状态</span><select id="dStatus">
        <option value=""${!f.status?" selected":""}>全部</option>
        <option value="new"${f.status==="new"?" selected":""}>新发现</option>
        <option value="following"${f.status==="following"?" selected":""}>跟进中</option>
        <option value="ignored"${f.status==="ignored"?" selected":""}>已忽略</option>
        <option value="done"${f.status==="done"?" selected":""}>已处理</option>
      </select></div>
      <div class="field"><span>排序</span><select id="dSort">
        <option value="pay_desc"${f.sort==="pay_desc"?" selected":""}>支付买家数 高→低</option>
        <option value="date_desc"${f.sort==="date_desc"?" selected":""}>统计日 新→旧</option>
        <option value="rank_asc"${f.sort==="rank_asc"?" selected":""}>榜单排名 前→后</option>
      </select></div>
      <button class="btn ghost" id="dReset">重置</button>
    </div>
    <div class="bar" style="font-size:12.5px;color:var(--ink-2);flex-wrap:wrap">
      <span>共 <b>${nf(d.total)}</b> 个新上榜款</span>
      ${d.status_counts && Object.keys(d.status_counts).length ? `<span>状态：${Object.entries(d.status_counts).map(([k,v])=>esc(k)+" "+v).join(" · ")}</span>` : ""}
      <span>时间差口径：本期统计日 − 上期统计日 ≈ 7 天；标注在每张卡片上</span>
    </div>
    ${!d.items.length ? `<div class="card empty">${I.empty}<b>差异池还没有数据</b><div>点「抓取本期差异」，系统会拿最新一期和上期对比，把新上榜的款放进来</div></div>`
    : `<div class="grid">${d.items.map(r => `
      <div class="pcard" data-diff="${r.id}">
        <div class="imgbox">
          <img loading="lazy" referrerpolicy="no-referrer" src="${esc(r.img_url || PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" alt="">
          <div class="src">新上榜</div>
        </div>
        <div class="body">
          <div class="nm" title="${esc(r.item_title||"")}">${esc(r.item_title || r.title_key)}</div>
          <div class="meta"><span>${r.pay_buyers_raw ? esc(r.pay_buyers_raw) : "买家 "+nf(r.pay_buyers)}</span>
            ${r.rank_no ? `<span>榜单第 ${r.rank_no}</span>` : ""}</div>
          <div class="meta"><span style="color:var(--ink-3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(r.shop_name||"-")}</span>
            ${r.item_url ? `<a href="${esc(r.item_url)}" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:none;white-space:nowrap">商品页 ↗</a>` : ""}</div>
          <div class="meta" style="font-size:11px;color:var(--ink-3)">
            <span title="本期统计日">本期 ${esc(r.cur_stat_date||"-")}</span>
            <span title="上期统计日">对比 ${esc(r.prev_stat_date||"首次")}</span>
            <span class="pill ${r.status==="new"?"up":""}">${esc({new:"新发现",following:"跟进中",ignored:"已忽略",done:"已处理"}[r.status]||r.status)}</span>
          </div>
          <div class="meta" style="gap:6px;flex-wrap:wrap">
            ${r.status!=="ignored" ? `<button class="btn sm" data-dst="ignored" data-did="${r.id}">忽略</button>` : ""}
            ${r.status!=="following" ? `<button class="btn sm" data-dst="following" data-did="${r.id}">加入跟进</button>` : ""}
            ${r.status!=="done" ? `<button class="btn sm" data-dst="done" data-did="${r.id}">已处理</button>` : ""}
          </div>
        </div>
      </div>`).join("")}</div>
      <div class="pager"><span>共 ${nf(d.total)} 个 · 第 ${d.page} 页</span>
        <span class="gl"><button class="btn sm" data-dpg="${d.page-1}"${d.page<=1?" disabled":""}>上一页</button>
        <button class="btn sm" data-dpg="${d.page+1}"${d.page*20>=d.total?" disabled":""}>下一页</button></span></div>`}
  `;
  $("#dDate").onchange = () => { S.diffF.date = $("#dDate").value; S.diffF.page=1; render(); };
  $("#dStatus").onchange = () => { S.diffF.status = $("#dStatus").value; S.diffF.page=1; render(); };
  $("#dSort").onchange = () => { S.diffF.sort = $("#dSort").value; S.diffF.page=1; render(); };
  $("#dReset").onclick = () => { S.diffF={date:"",status:"",sort:"pay_desc",page:1}; render(); };
  $("#dSnap").onclick = async () => {
    const b = $("#dSnap"); b.disabled=true; b.textContent="正在比对...";
    try {
      const r = await api("/rank-diff/snapshot", {method:"POST"});
      toast(`差异抓取完成：新增 ${r.inserted} 款，剔除噪音 ${r.skipped_noise} 款（${r.prev_date} → ${r.cur_date}）`);
      S.diffF = {date:"",status:"",sort:"pay_desc",page:1};
      render(); loadBadges();
    } catch(e){ toast(e.message,true); b.disabled=false; b.textContent="抓取本期差异"; }
  };
  $$("[data-dst]").forEach(b => b.onclick = async () => {
    try { await api(`/rank-diff/${b.dataset.did}`,{method:"PATCH",body:JSON.stringify({status:b.dataset.dst})});
      toast("状态已更新"); render(); loadBadges(); } catch(e){ toast(e.message,true); }
  });
  $$("[data-dpg]").forEach(b => b.onclick = () => { S.diffF.page=Number(b.dataset.dpg); render(); });
}

/* ============ 视图：店铺缺口 / 校准（从对标看板拆出的工具区） ============ */
function bindShopGap(){
  $$("[data-shop]").forEach(b => b.onclick = () => {
    S.oppF.view = "shopdetail"; S.oppF.shop = b.dataset.shop;
    S.oppF.type = "not_covered"; S.oppF.page = 1;
    S.oppF.level = b.dataset.mode === "blank" ? "none" : "";
    S.oppF.sort = "own_score_asc";
    S.view = "opp";       // 下钻到机会点明细
    render();
  });
}
function bindCalib(){
  $$("[data-cv]").forEach(b => b.onclick = () => judgeCalib(b.dataset.pk, b.dataset.cv));
  if ($("#calMore")) $("#calMore").onclick = async () => { S.calib = null; await loadCalib(); render(); };
  if ($("#calHist")) $("#calHist").onclick = () => openCalibHistory();
}
async function viewTools(){
  const sub = S.toolsSub || (S.toolsSub = "shop");
  $("#app").innerHTML = `
    <div class="bar">
      <div class="seg">
        <button data-ts="shop" class="${sub==="shop"?"on":""}">按店铺看缺口</button>
        <button data-ts="calib" class="${sub==="calib"?"on":""}" title="我抽样、你判定，判定用来反推阈值">校准（开发期）</button>
      </div>
      <div class="spacer"></div>
      <span class="chip" style="height:34px">这两个是工具，不进日常选品主流程</span>
    </div>
    <div id="toolsBody"></div>`;
  $$("[data-ts]").forEach(b => b.onclick = () => { S.toolsSub = b.dataset.ts; S.calib = null; render(); });
  const body = $("#toolsBody");
  if (sub === "shop") {
    if (!S.shopGap || !S.shopGap.run_id) {
      try { S.shopGap = await api("/market/shop-gap?sample=6"); }
      catch(e){ S.shopGap = {shops:[],summary:{},error:e.message}; }
    }
    body.innerHTML = shopGapHtml();
    bindShopGap();
  } else {
    if (!S.calib) await loadCalib();
    body.innerHTML = calibHtml();
    bindCalib();
  }
}

'''
anchor = "async function viewOpp(){"
if anchor not in s:
    raise SystemExit("找不到 viewOpp 锚点")
s = s.replace(anchor, VIEWS + anchor, 1)
p.write_text(s, encoding="utf-8")
print("viewDiff / viewTools 已插入")

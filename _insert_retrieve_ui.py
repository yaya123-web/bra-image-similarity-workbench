# -*- coding: utf-8 -*-
from pathlib import Path
p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "async function viewRetrieveCalib(" in s:
    print("已存在"); raise SystemExit(0)

UI = r'''
/* ============ 检索式校准：选市场款 → 看Top5 → 点哪个是真同款 ============
   运营要的是「这5个里哪个对」，比问卷式同款/不同款自然。
   反馈写入 calib 表，喂给经验模型。 */
async function viewRetrieveCalib(){
  const st = S.retCalib || (S.retCalib = { sources:null, cur:null, result:null, loading:false });
  if (!st.sources) {
    try { const d = await api("/calib/retrieve-sources?limit=80"); st.sources = d.items || []; }
    catch(e){ st.sources = []; toast(e.message, true); }
  }
  const cur = st.cur;
  const q = cur || (st.sources[0]);

  $("#app").innerHTML = `
    <div class="bar">
      <div style="font-size:15px;font-weight:680">找同款 · 校准</div>
      <span class="chip" style="height:34px">共 ${nf(st.sources.length)} 个市场款可校准</span>
      <div class="spacer"></div>
      <button class="btn" id="rcBack">← 返回工具区</button>
    </div>
    <div class="grid g2" style="align-items:start">
      <section class="sec card pad">
        <div class="sec-h"><h2>① 选一个市场款</h2><span class="n">未判过的排前面</span></div>
        <div style="max-height:640px;overflow:auto;margin-top:6px">
          ${st.sources.map((x,i)=>`
            <div class="row ${q && x.source_key===q.source_key && x.source_type===q.source_type?'hl':''}"
                 data-src="${esc(x.source_type)}" data-key="${esc(x.source_key)}"
                 style="cursor:pointer;padding:7px 8px;border-radius:8px">
              <img class="thumb" loading="lazy" src="${esc(x.img_url||PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" alt="">
              <div style="min-width:0"><div class="t-title" style="font-size:12.5px">${esc(x.title||x.source_key)}</div>
                <div class="t-sub"><i>${esc(x.shop||srcName(x.source_type))}</i>${x.judged?'<i class="pill ok">已判</i>':''}</div></div>
            </div>`).join('')}
        </div>
      </section>
      <section class="sec card pad">
        <div class="sec-h"><h2>② 找最像的 · 点出真同款</h2><span class="n">我店 + 聚水潭各 Top5</span></div>
        ${!q ? `<div class="empty">请先选一个市场款</div>` : `
          <div style="display:flex;gap:10px;align-items:center;margin:8px 0 14px;padding:8px;background:var(--bg-2);border-radius:8px">
            <img src="${esc(q.img_url||PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" style="width:56px;height:56px;object-fit:cover;border-radius:6px">
            <div style="min-width:0"><div style="font-size:12.5px;font-weight:600">${esc(q.title||q.source_key)}</div>
              <div style="font-size:11px;color:var(--ink-3)">点右边任一款的「是同款」完成校准</div></div>
          </div>
          ${st.loading ? `<div class="empty">正在找最像的款…</div>` : ''}
          ${['own','jst'].map(tag=>{
            const list=(st.result||{})[tag]||[];
            const label=tag==='own'?'我店已上架':'聚水潭可做款';
            return `<div style="margin-bottom:14px">
              <div style="font-size:12px;font-weight:600;color:var(--ink-2);margin-bottom:6px">${label}</div>
              ${list.length===0?`<div class="t-sub">暂无候选</div>`:list.map(x=>`
                <div class="row" style="padding:6px 8px">
                  <img class="thumb" loading="lazy" src="${esc(x.img_url||PLACEHOLDER)}" onerror="this.src='${PLACEHOLDER}'" alt="">
                  <div style="min-width:0;flex:1"><div class="t-title" style="font-size:12px">${esc(x.title||x.style_code||x.source_key)}</div>
                    <div class="t-sub"><i>相似 ${pct(x.score)}</i></div></div>
                  <button class="btn sm primary" data-pick="${esc(x.source_type)}" data-pkey="${esc(x.source_key)}"
                          data-score="${x.score}">是同款</button>
                </div>`).join('')}
            </div>`;
          }).join('')}
          <button class="btn" id="rcNone" style="width:100%">这几个都不是同款（下一款）</button>
        `}
      </section>
    </div>`;

  $("#rcBack").onclick = () => { S.toolsSub="calib"; render(); };
  document.querySelectorAll('[data-src][data-key]').forEach(el=>{
    el.onclick = async () => {
      st.cur = { source_type:el.dataset.src, source_key:el.dataset.key,
                 title:el.querySelector('.t-title')?.textContent,
                 img_url:el.querySelector('img')?.src };
      st.result = null; st.loading = true; render();
      try { st.result = await api("/calib/retrieve", {method:"POST",
        body:JSON.stringify({query:{source_type:st.cur.source_type,source_key:st.cur.source_key},top_k:5})}); }
      catch(e){ toast(e.message,true); }
      st.loading=false; render();
    };
  });
  document.querySelectorAll('[data-pick]').forEach(el=>{
    el.onclick = async () => {
      if (!q) return;
      try {
        await api("/calib/retrieve-judge", {method:"POST", body:JSON.stringify({
          query_source_type:q.source_type, query_source_key:q.source_key,
          picked_source_type:el.dataset.pick, picked_source_key:el.dataset.pkey,
          picked_score:Number(el.dataset.score)})});
        toast("已记录，经验模型下次重训会吸收这条");
        st.cur=null; st.result=null;
        if (st.sources) st.sources = st.sources.filter(x=>!(x.source_key===q.source_key&&x.source_type===q.source_type));
      } catch(e){ toast(e.message,true); }
      render();
    };
  });
  if ($("#rcNone")) $("#rcNone").onclick = () => { st.cur=null; st.result=null; render(); };
  // 自动加载第一个的候选
  if (q && !st.result && !st.loading) {
    st.loading=true;
    api("/calib/retrieve",{method:"POST",body:JSON.stringify({
      query:{source_type:q.source_type,source_key:q.source_key},top_k:5})})
      .then(d=>{st.result=d}).catch(e=>toast(e.message,true)).finally(()=>{st.loading=false;render();});
  }
}

'''
anchor = "async function viewBatchCalib(){"
if anchor not in s:
    raise SystemExit("锚点不存在")
s = s.replace(anchor, UI + anchor, 1)
p.write_text(s, encoding="utf-8")
print("检索式校准 UI 已插入")

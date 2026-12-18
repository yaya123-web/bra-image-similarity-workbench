# -*- coding: utf-8 -*-
from pathlib import Path
p = Path("index.html")
s = p.read_text(encoding="utf-8")
if "async function viewGuide(" in s:
    print("已存在"); raise SystemExit(0)

UI = r'''
/* ============ 使用说明：小白也能看懂「在哪找、数据从哪来、怎么操作」 ============ */
async function viewGuide(){
  $("#app").innerHTML = `
    <div class="bar">
      <div style="font-size:16px;font-weight:680">使用说明 · 一眼看懂怎么用</div>
      <div class="spacer"></div>
      <button class="btn" data-go="opp">回到机会点识别</button>
    </div>

    <section class="sec"><div class="card pad">
      <div style="font-size:15px;font-weight:680;margin-bottom:6px">这套系统帮你做什么</div>
      <div style="font-size:13px;line-height:1.8;color:var(--ink-2)">
        一句话：<b>从市场上正在卖得好的款里，找出「我店还没有、聚水潭能拿到货」的款</b>，帮你决定跟哪个款。<br>
        流程是：<b>市场爆款 → 比对我店 → 找聚水潭同款货源</b>。三个环节各对应下面的功能。
      </div>
    </div></section>

    <section class="sec"><div class="card pad">
      <div style="font-size:15px;font-weight:680;margin-bottom:10px">① 市场款的数据从哪来</div>
      <table style="width:100%;border-collapse:collapse;font-size:12.5px">
        <thead><tr style="text-align:left;border-bottom:1px solid var(--line)">
          <th style="padding:8px 6px">来源</th><th style="padding:8px 6px">数据取自</th>
          <th style="padding:8px 6px">进入门槛</th><th style="padding:8px 6px">说明</th></tr></thead>
        <tbody>
          <tr style="border-bottom:1px solid var(--line-soft)">
            <td style="padding:8px 6px"><b>生意参谋榜单</b></td>
            <td style="padding:8px 6px">文胸类目排名前 100</td>
            <td style="padding:8px 6px">榜单前100即可</td>
            <td style="padding:8px 6px;color:var(--ink-3)">平台官方热销榜，最稳的市场信号</td></tr>
          <tr>
            <td style="padding:8px 6px"><b>竞店新品</b></td>
            <td style="padding:8px 6px">竞店最近上架的款</td>
            <td style="padding:8px 6px">上架≤30天销量≥200；31–60天≥600</td>
            <td style="padding:8px 6px;color:var(--ink-3)">新品刚上架销量天然低，门槛卡得紧，进来的少但都是已起量的</td></tr>
        </tbody>
      </table>
      <div style="font-size:11.5px;color:var(--ink-3);margin-top:8px;line-height:1.6">
        「竞店爆款（历史高销量）」已按你的要求停用，数据仍在库里，随时可恢复。<br>
        数据来源在「机会点识别」页的<b>市场来源</b>下拉框里切换：生意参谋榜单 / 竞店新品。
      </div>
    </div></section>

    <section class="sec"><div class="card pad">
      <div style="font-size:15px;font-weight:680;margin-bottom:10px">② 竞店机会点在哪找</div>
      <div style="font-size:13px;line-height:1.9;color:var(--ink-2)">
        <b>入口</b>：左侧导航第一个「机会点识别」→ 先点右上角<b>重新扫描</b>（约30秒）→ 下方按四档列出。<br>
        <b>四档怎么理解</b>：
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;margin-top:10px">
        <div style="background:var(--bg-2);padding:10px;border-radius:8px">
          <div style="font-weight:650;font-size:12.5px">完全空白·可跟</div>
          <div style="font-size:11.5px;color:var(--ink-3);margin-top:3px">我店连相似款都没有，可放心跟</div></div>
        <div style="background:var(--bg-2);padding:10px;border-radius:8px">
          <div style="font-weight:650;font-size:12.5px">高度相似·先比对</div>
          <div style="font-size:11.5px;color:var(--ink-3);margin-top:3px">我店有很像的，点开大图确认是不是已有</div></div>
        <div style="background:var(--bg-2);padding:10px;border-radius:8px">
          <div style="font-weight:650;font-size:12.5px">弱相似·可参考</div>
          <div style="font-size:11.5px;color:var(--ink-3);margin-top:3px">只有点沾边，参考价值低</div></div>
        <div style="background:var(--bg-2);padding:10px;border-radius:8px">
          <div style="font-weight:650;font-size:12.5px">同款·已有</div>
          <div style="font-size:11.5px;color:var(--ink-3);margin-top:3px">我店已经上架，不用做</div></div>
      </div>
    </div></section>

    <section class="sec"><div class="card pad">
      <div style="font-size:15px;font-weight:680;margin-bottom:6px">③ 怎么让识别越来越准（校准）</div>
      <div style="font-size:13px;line-height:1.8;color:var(--ink-2)">
        <b>入口</b>：导航「店铺缺口 · 校准」→「找同款 · 校准」。<br>
        <b>怎么用</b>：左边选一个市场款 → 右边列出我店和聚水潭<b>最像的各5个</b> → 点哪个是<b>真同款</b>。<br>
        你每点一次，系统就记住一条经验；点得越多，后面识别同款越准、不像的也不会被拉进相似款。
        这是从你过去的 800 多次判定里学出来的，不是死记某一条。
      </div>
    </div></section>

    <section class="sec"><div class="card pad">
      <div style="font-size:15px;font-weight:680;margin-bottom:6px">④ 其他功能速查</div>
      <div style="font-size:12.5px;line-height:1.9;color:var(--ink-2)">
        <b>上新监控</b>：聚水潭最近建款的款，看有没有新款可上（同款已自动去重，只留一条有图的）。<br>
        <b>市场竞品库</b>：单独查市场款的明细，可按来源/店铺/价格筛。<br>
        <b>差异池 / 候选池</b>：你手动标记过的款——差异池是「不像的」，候选池是「想跟的」。<br>
        <b>按店铺看缺口</b>：我店哪个店铺的款最少，快速定位空白。
      </div>
    </div></section>

    <div style="text-align:center;color:var(--ink-3);font-size:11.5px;padding:12px">
      有看不懂的地方，或想调整说明内容，直接跟我说。
    </div>`;

  $("#app").querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>{S.view=b.dataset.go;render();});
}

'''
anchor = "async function viewRetrieveCalib(){"
if anchor not in s:
    raise SystemExit("锚点不存在")
s = s.replace(anchor, UI + anchor, 1)
p.write_text(s, encoding="utf-8")
print("使用说明页已插入")

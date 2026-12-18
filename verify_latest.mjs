import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
const errs = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.text);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
};
const ev = (e) => send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true });
const val = async (e) => (await ev(e)).result.result.value;

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1100, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4200);

// 1) 状态筛选下拉 + 计数
const statusOpts = await val(`JSON.stringify([...(document.querySelector('#oStatus')?.options||[])].map(o=>o.textContent))`);
console.log("我的处理下拉:", statusOpts);

// 2) 来源筛选：全部 / rank / comp 的条数
const srcCounts = {};
for (const [k, v] of [["all", ""], ["rank", "rank"], ["comp", "comp"]]) {
  await val(`(() => { const s=document.querySelector('#oSrc'); s.value='${v}'; s.onchange(); return 1; })()`);
  await sleep(2200);
  srcCounts[k] = await val(`(document.querySelector('.pager span')||{}).textContent || 'no-pager'`);
}
console.log("来源筛选条数:", JSON.stringify(srcCounts));
// 复位来源
await val(`(() => { const s=document.querySelector('#oSrc'); s.value=''; s.onchange(); return 1; })()`);
await sleep(2000);

// 3) 缺口下钻：标签高亮 + 返回按钮
await val(`document.querySelector('#oView button[data-v="shop"]').click()`);
await sleep(2800);
await val(`(() => { const b=[...document.querySelectorAll('[data-shop]')][1] || document.querySelector('[data-shop]'); if(b) b.click(); return 1; })()`);
await sleep(2800);
const drill = await val(`JSON.stringify({
  onTabs: [...document.querySelectorAll('#oView button.on')].map(b=>b.textContent.trim()),
  banner: (document.querySelector('.card')?.innerText||'').slice(0,60),
  hasBack: !!document.querySelector('#oBackShop'),
  level: document.querySelector('#oLevel')?.value
})`);
console.log("缺口下钻:", drill);
// 点返回
await val(`document.querySelector('#oBackShop')?.click()`);
await sleep(2200);
console.log("返回后高亮:", await val(`JSON.stringify([...document.querySelectorAll('#oView button.on')].map(b=>b.textContent.trim()))`));

// 4) 按钮状态：找一条未处理的点「加入跟进」
await val(`(() => { const s=document.querySelector('#oSrc'); s.value=''; s.onchange(); return 1; })()`);
await sleep(1800);
const beforeBtn = await val(`(() => {
  const cards=[...document.querySelectorAll('.opp')];
  const c=cards.find(x=>[...x.querySelectorAll('[data-ost]')].some(b=>b.dataset.v==='following'));
  if(!c) return 'no-card';
  const t=c.querySelector('.t-title')?.textContent.slice(0,20);
  const b=[...c.querySelectorAll('[data-ost]')].find(x=>x.dataset.v==='following');
  return JSON.stringify({title:t, status:b?.textContent.trim(), disabled:b?.disabled, oid:b?.dataset.ost});
})()`);
console.log("点击前按钮:", beforeBtn);
// 点它
await val(`(() => {
  const cards=[...document.querySelectorAll('.opp')];
  const c=cards.find(x=>[...x.querySelectorAll('[data-ost]')].some(b=>b.dataset.v==='following'&&!b.disabled));
  if(!c) return 0;
  const b=[...c.querySelectorAll('[data-ost]')].find(x=>x.dataset.v==='following'&&!x.disabled);
  b.click(); return 1;
})()`);
await sleep(2600);
const afterBtn = await val(`(() => {
  const cards=[...document.querySelectorAll('.opp')];
  const all=[...document.querySelectorAll('[data-ost]')].filter(b=>b.dataset.v==='following');
  const hit=all.find(b=>b.textContent.includes('跟进中'));
  return JSON.stringify({toast:(document.querySelector('.toast')||{}).textContent||'', hasFollowingBtn:!!hit, followingCount:all.filter(b=>b.textContent.includes('跟进中')).length});
})()`);
console.log("点击后按钮:", afterBtn);
console.log("状态下拉(更新后):", await val(`JSON.stringify([...(document.querySelector('#oStatus')?.options||[])].map(o=>o.textContent))`));

// 5) 用「我的处理 → 跟进中」筛选，确认能筛出
await val(`(() => { const s=document.querySelector('#oStatus'); s.value='following'; s.onchange(); return 1; })()`);
await sleep(2400);
console.log("跟进中筛选:", await val(`JSON.stringify({
  total:(document.querySelector('.pager span')||{}).textContent||'no-pager',
  cards:document.querySelectorAll('.opp').length
})`));

// 截图
const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/verify_latest.png", Buffer.from(s.result.data, "base64"));
console.log("JS 异常:", errs.length ? errs.slice(0, 3) : "无");
ws.close();

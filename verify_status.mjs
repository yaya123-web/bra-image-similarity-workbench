import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0; const p = new Map(); const errs = [];
ws.onmessage = (e) => { const m = JSON.parse(e.data);
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.text);
  if (m.id && p.has(m.id)) { p.get(m.id)(m); p.delete(m.id); } };
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise(r => p.set(id, r)); };
const val = async (e) => (await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true })).result.result.value;

await send("Page.enable"); await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200); await send("Page.reload", { ignoreCache: true }); await sleep(4200);

// 明确切回「按档位」+ 清掉所有筛选
await val(`(() => {
  document.querySelector('#oView button[data-v="type"]')?.click();
  return 1;
})()`);
await sleep(2400);
await val(`(() => {
  const st=document.querySelector('#oStatus'); if(st && st.value){st.value='';st.onchange();}
  return 1;
})()`);
await sleep(2200);

const before = await val(`JSON.stringify({
  cards:document.querySelectorAll('.opp').length,
  onTabs:[...document.querySelectorAll('#oView button.on')].map(x=>x.textContent.trim()),
  statusVal:document.querySelector('#oStatus')?.value,
  followingBtns:[...document.querySelectorAll('[data-ost][data-v="following"]')].length,
  alreadyFollowing:[...document.querySelectorAll('[data-ost][data-v="following"]')].filter(b=>b.textContent.includes('跟进中')).length
})`);
console.log("点击前:", before);

// 点一条未跟进的
const clicked = await val(`(() => {
  const b=[...document.querySelectorAll('[data-ost][data-v="following"]')].find(x=>!x.disabled && !x.textContent.includes('跟进中'));
  if(!b) return 'none';
  b.click(); return b.dataset.ost;
})()`);
console.log("点击的 oid:", clicked);
await sleep(2800);

const after = await val(`JSON.stringify({
  toast:(document.querySelector('.toast')||{}).textContent||'',
  followingBtns:[...document.querySelectorAll('[data-ost][data-v="following"]')].length,
  marked:[...document.querySelectorAll('[data-ost][data-v="following"]')].filter(b=>b.textContent.includes('跟进中')).length,
  disabledNow:[...document.querySelectorAll('[data-ost][data-v="following"]')].filter(b=>b.disabled).length,
  statusOpts:[...(document.querySelector('#oStatus')?.options||[])].map(o=>o.textContent)
})`);
console.log("点击后:", after);

// 用「跟进中」筛，看能否筛出
await val(`(() => { const s=document.querySelector('#oStatus'); s.value='following'; s.onchange(); return 1; })()`);
await sleep(2600);
const filtered = await val(`JSON.stringify({
  total:(document.querySelector('.pager span')||{}).textContent||'no-pager',
  cards:document.querySelectorAll('.opp').length,
  firstCard:(document.querySelector('.opp .t-title')||{}).textContent||''
})`);
console.log("跟进中筛选:", filtered);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/verify_status.png", Buffer.from(s.result.data, "base64"));
console.log("JS 异常:", errs.length ? errs.slice(0,3) : "无");
ws.close();

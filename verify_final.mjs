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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1100, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200); await send("Page.reload", { ignoreCache: true }); await sleep(4500);

console.log("来源下拉:", await val(`JSON.stringify([...(document.querySelector('#oSrc')?.options||[])].map(o=>o.textContent.trim()))`));

// 切到竞店新品
await val(`(() => { const s=document.querySelector('#oSrc'); s.value='search'; s.onchange(); return 1; })()`);
await sleep(2800);
const info = await val(`JSON.stringify({
  total:(document.querySelector('.pager span')||{}).textContent||'no-pager',
  cards:document.querySelectorAll('.opp').length,
  srcPills:[...document.querySelectorAll('.opp .t-sub .pill')].slice(0,5).map(x=>x.textContent.trim()),
  estTags:[...document.querySelectorAll('.opp .t-sub i')].filter(x=>x.textContent.includes('预计上架')).slice(0,5).map(x=>x.textContent.trim())
})`);
console.log("竞店新品页:", info);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/verify_xinpin_final.png", Buffer.from(s.result.data, "base64"));
console.log("JS 异常:", errs.length ? errs.slice(0,3) : "无");
ws.close();

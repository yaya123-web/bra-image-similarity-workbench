import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
await new Promise((r) => (ws.onopen = r));
const send = (method, params = {}) => {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
};
const ev = (expr) => send("Runtime.evaluate", { expression: expr, returnByValue: true });

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1000, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4200);

// 排序改成相似分高→低，再用最小分筛到 0.97，把那几条高分卡筛出来
await ev(`(() => {
  const s = document.querySelector('#oSort'); if (s) s.value = 'own_score_desc';
  const mn = document.querySelector('#oMin'); if (mn) mn.value = '0.97';
  document.querySelector('#oGo').click(); return 'ok';
})()`);
await sleep(3500);

const r = await ev(`(() => {
  const cards = [...document.querySelectorAll('.opp')];
  const t = cards.find(c => (c.innerText||'').includes('聚水潭款号') || (c.innerText||'').includes('我店在做的款'));
  if (!t) return 'not-found cards=' + cards.length + ' texts=' + cards.map(c=>(c.querySelector('.cl')||{}).innerText).slice(0,3).join('|');
  t.scrollIntoView({block:'start'});
  return 'found';
})()`);
console.log("定位:", r.result.result.value);
await sleep(900);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/jst_map_card.png", Buffer.from(s.result.data, "base64"));

const info = await ev(`(() => {
  const c = [...document.querySelectorAll('.opp')].find(x => (x.innerText||'').includes('我店在做的款'));
  if (!c) return 'none';
  return JSON.stringify({cls: [...c.querySelectorAll('.cl')].map(e=>e.innerText.replace(/\\n/g,' ')),
    card: c.querySelector('.opp-item .t, .opp-item') ? c.innerText.slice(0,260) : ''});
})()`);
console.log(info.result.result.value);
ws.close();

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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1200, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(4000);

await ev(`document.querySelector('#oView button[data-v="shop"]').click()`);
await sleep(3200);

// 点第一个店铺的「看这 N 个」
const r1 = await ev(`(() => {
  const b = document.querySelector('[data-shop]');
  if (!b) return 'no-btn';
  const shop = b.dataset.shop; b.click(); return shop;
})()`);
console.log("点店铺 =>", r1.result.result.value);
await sleep(3200);

const r2 = await ev(`JSON.stringify({
  cards: document.querySelectorAll('.opp').length,
  shopChip: (document.querySelector('#oShopX')||{}).textContent,
  typeVisible: getComputedStyle(document.querySelector('#oType')).display,
  firstTitle: (document.querySelector('.opp .t-title')||{}).textContent,
  total: (document.querySelector('.pager span')||{}).textContent,
})`);
console.log("筛选后:", r2.result.result.value);

const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/shop_filtered.png", Buffer.from(s.result.data, "base64"));
ws.close();

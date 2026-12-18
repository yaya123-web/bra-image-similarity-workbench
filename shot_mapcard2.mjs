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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1050, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp?min=0.97&type=" });
await sleep(1300);
await send("Page.reload", { ignoreCache: true });
await sleep(4500);

const r = await ev(`(() => {
  const cards = [...document.querySelectorAll('.opp')];
  const cls = cards.map(c => [...c.querySelectorAll('.cl')].map(e => e.innerText.split('\\n')[0]).join(' / '));
  const hit = cards.findIndex(c => (c.innerText||'').includes('我店在做的款'));
  if (hit >= 0) cards[hit].scrollIntoView({block:'start'});
  return JSON.stringify({cards: cards.length, hit: hit,
    firstThree: cls.slice(0, 3),
    hitText: hit >= 0 ? cards[hit].querySelector('.opp-col:nth-child(3)').innerText.slice(0, 160) : ''});
})()`);
console.log(r.result.result.value);
await sleep(900);
const s = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/jst_map_card.png", Buffer.from(s.result.data, "base64"));
ws.close();

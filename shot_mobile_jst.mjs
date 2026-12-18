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

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 414, height: 1000, deviceScaleFactor: 1, mobile: true });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(3500);

// 滚到第一张卡片的聚水潭栏
await send("Runtime.evaluate", {
  expression: `(() => {
    const cards = document.querySelectorAll('.opp');
    if (!cards.length) return 'no-card';
    const cols = cards[0].querySelectorAll('.opp-col');
    if (cols[2]) cols[2].scrollIntoView({block:'center'});
    return 'scrolled ' + cols.length;
  })()`,
  returnByValue: true,
});
await sleep(1200);
const r = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/opp_m_jst.png", Buffer.from(r.result.data, "base64"));

const m = await send("Runtime.evaluate", {
  expression: `(() => {
    const strips = document.querySelectorAll('.more-strip');
    const over = [];
    document.querySelectorAll('*').forEach(el => {
      if (el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).overflowX === 'visible') {
        over.push(el.className + ':' + el.scrollWidth + '/' + el.clientWidth);
      }
    });
    return JSON.stringify({strips: strips.length, sw: document.documentElement.scrollWidth,
      vw: document.documentElement.clientWidth, over: over.slice(0,5)});
  })()`,
  returnByValue: true,
});
console.log(m.result.result.value);
ws.close();

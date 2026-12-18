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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1100, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
await sleep(1200);
await send("Page.reload", { ignoreCache: true });
await sleep(3500);

// 找第一个「看我店款的市场同款」按钮并点它
const r1 = await send("Runtime.evaluate", {
  expression: `(() => {
    const b = document.querySelector('[data-omkt]');
    if (!b) return 'no-button';
    b.click();
    return 'clicked:' + b.dataset.omkt;
  })()`,
  returnByValue: true,
});
console.log("click =>", r1.result.result.value);
await sleep(3500);

const r2 = await send("Page.captureScreenshot", { format: "png" });
writeFileSync("shots/own_market_panel.png", Buffer.from(r2.result.data, "base64"));

const r3 = await send("Runtime.evaluate", {
  expression: `(() => {
    const s = document.querySelector('.mask .sheet');
    if (!s) return 'no-sheet';
    return JSON.stringify({h3: s.querySelector('h3')?.textContent, rows: s.querySelectorAll('.row').length,
      txt: s.innerText.slice(0, 420)});
  })()`,
  returnByValue: true,
});
console.log(r3.result.result.value);
ws.close();

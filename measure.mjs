const PORT = 9334;
const sleep = (ms) => new Promise(r => setTimeout(r, ms));

async function main() {
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
  const page = list.find(t => t.type === "page");
  if (!page) throw new Error("没有可用的页面");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let seq = 0; const pending = new Map();
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  };
  await new Promise(r => ws.onopen = r);
  const send = (method, params = {}) => {
    const id = ++seq;
    ws.send(JSON.stringify({ id, method, params }));
    return new Promise(r => pending.set(id, r));
  };

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride",
    { width: 414, height: 900, deviceScaleFactor: 1, mobile: true });
  await send("Page.navigate", { url: "http://127.0.0.1:8848/#opp" });
  await sleep(1500);
  await send("Page.reload", { ignoreCache: true });
  await sleep(8000);

  const r = await send("Runtime.evaluate", {
    expression: `(() => {
      const vw = document.documentElement.clientWidth;
      const sw = document.documentElement.scrollWidth;
      const out = [];
      for (const el of document.querySelectorAll("*")) {
        const b = el.getBoundingClientRect();
        if (b.width > vw + 1) {
          out.push({
            tag: el.tagName.toLowerCase(),
            cls: (el.className || "").toString().slice(0, 40),
            id: el.id || "",
            w: Math.round(b.width),
            left: Math.round(b.left)
          });
        }
      }
      out.sort((a, b) => b.w - a.w);
      return JSON.stringify({ vw, sw, bodyW: document.body.getBoundingClientRect().width,
                              offenders: out.slice(0, 12) }, null, 1);
    })()`,
    returnByValue: true,
  });
  console.log(r.result.result.value);
  ws.close();
}
main().catch(e => { console.error("ERR", e.message); process.exit(1); });

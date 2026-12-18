import { writeFileSync } from "node:fs";
const PORT = 9334;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
const page = list.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0;
const pending = new Map();
const errors = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
    errors.push(m.params.args.map((a) => a.value || a.description || "").join(" "));
  }
  if (m.method === "Runtime.exceptionThrown") {
    errors.push("EXC " + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
  }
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
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 1200, deviceScaleFactor: 1, mobile: false });

const views = [
  ["view_today", ""],
  ["view_opp", "#opp"],
  ["view_new", "#new"],
  ["view_comp", "#comp"],
  ["view_cand", "#cand"],
];
for (const [label, hash] of views) {
  await send("Page.navigate", { url: "http://127.0.0.1:8848/" + hash });
  await sleep(2600);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(`shots/${label}.png`, Buffer.from(r.result.data, "base64"));
  const m = await send("Runtime.evaluate", {
    expression: "JSON.stringify({sw:document.documentElement.scrollWidth,vw:document.documentElement.clientWidth,txt:(document.body.innerText||'').slice(0,120)})",
    returnByValue: true,
  });
  console.log(label, m.result.result.value.slice(0, 200));
}
console.log("\nJS 错误数:", errors.length);
errors.slice(0, 10).forEach((e) => console.log("  ", e.slice(0, 200)));
ws.close();

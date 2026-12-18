import { writeFileSync } from "node:fs";
const list = await (await fetch('http://127.0.0.1:9334/json/list')).json();
const page = list.find(t => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq = 0; const p = new Map();
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && p.has(m.id)) { p.get(m.id)(m); p.delete(m.id); } };
await new Promise(r => ws.onopen = r);
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise(r => p.set(id, r)); };
const expr = `(() => {
  const b = document.querySelector('[data-ocand]');
  if (!b) return 'none';
  const s = b.dataset.ocand;
  let parsed = '';
  try { const o = JSON.parse(s); parsed = Object.keys(o).join(',') + ' own=' + (o.own||[]).length + ' jst=' + (o.jst||[]).length + ' mi=' + String(o.mi||'').slice(0,40); }
  catch(e) { parsed = 'ERR ' + e.message; }
  return JSON.stringify({len:s.length, head:s.slice(0,200), parsed});
})()`;
const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true });
console.log(r.result.result.value);
ws.close();

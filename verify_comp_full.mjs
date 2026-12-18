import { writeFileSync } from "node:fs";
const list = await (await fetch('http://127.0.0.1:9334/json/list')).json();
const page = list.find(t=>t.type==='page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
let seq=0; const p=new Map(); const errs=[];
ws.onmessage=e=>{const m=JSON.parse(e.data); if(m.method==='Runtime.exceptionThrown')errs.push(m.params.exceptionDetails.text); if(m.id&&p.has(m.id)){p.get(m.id)(m);p.delete(m.id);}};
await new Promise(r=>ws.onopen=r);
const send=(method,params={})=>{const id=++seq;ws.send(JSON.stringify({id,method,params}));return new Promise(r=>p.set(id,r));};
const val=async e=>(await send('Runtime.evaluate',{expression:e,returnByValue:true,awaitPromise:true})).result.result.value;
const sleep=ms=>new Promise(r=>setTimeout(r,ms));

await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride',{width:1280,height:1000,deviceScaleFactor:1,mobile:false});
await send('Page.navigate',{url:'http://127.0.0.1:8848/#comp'});
await sleep(1200); await send('Page.reload',{ignoreCache:true}); await sleep(4000);

// 筛竞店新品
await val(`(()=>{const s=document.querySelector('#cSrc');s.value='search';document.querySelector('#cGo').click();return 1})()`);
await sleep(3000);
console.log('列表:', await val(`JSON.stringify({
  error:document.body.innerText.includes('数据库连接失败'),
  cards:document.querySelectorAll('.pcard').length,
  firstMeta:[...document.querySelectorAll('.pcard .meta')].slice(0,2).map(x=>x.innerText.replace(/\\n/g,' | ')),
  firstLink:[...document.querySelectorAll('.pcard a')].slice(0,2).map(a=>a.textContent.trim()+' -> '+a.href)
})`));
const s=await send('Page.captureScreenshot',{format:'png'});
writeFileSync('shots/verify_comp_full.png',Buffer.from(s.result.data,'base64'));

// 勾两条 + 点开始排查
await val(`(()=>{document.querySelectorAll('.pcard .selbox').forEach((x,i)=>{if(i<2)x.click()});return 1})()`);
await sleep(500);
await val(`(()=>{const b=[...document.querySelectorAll('button')].find(x=>x.textContent.includes('开始排查'));if(b){b.click();return 1}return 0})()`);
await sleep(3000);
console.log('排查提示:', await val(`(document.querySelector('.toast')||{}).textContent||'无toast'`));
console.log('JS异常:', errs.length?errs.slice(0,2):'无');
ws.close();

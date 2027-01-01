// node demo/page-test.js : runs the page's own script with a stub page, 200 random throws, and collects the end gap it reports (ball widths)
const fs=require("fs"),d=__dirname+"/",els={},ctx=new Proxy({},{get:(t,k)=>k==="createImageData"?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):()=>{},set:()=>true});
const mk=()=>({style:{},value:"-0.004",handlers:{},addEventListener(e,f){this.handlers[e]=f},setAttribute(){},getContext:()=>ctx,textContent:""});
global.document={getElementById:i=>els[i]??=mk(),createElement:mk};global.matchMedia=()=>({matches:true});global.requestAnimationFrame=()=>{};
const page=fs.readFileSync(d+"index.html","utf8"),js=page.slice(page.lastIndexOf("<script>")+8,page.lastIndexOf("</script>"));
new Function(fs.readFileSync(d+"engine.js","utf8").replace(/if\(typeof module.*/,"")+fs.readFileSync(d+"weights.js","utf8")+js)();
const r={};for(let n=0;n<200;n++){els.next.onclick();for(const g of[-.005,-.004,0,.003,.009]){els.g.value=String(g);els.g.handlers.input();const s=els.say.textContent;(r[g]??=[]).push([+/After (\d+)/.exec(s)[1],/less than/.test(s)?.05:+/are ([\d.]+) ball/.exec(s)[1]])}}
for(const g in r){const e=r[g].map(x=>x[1]).sort((a,b)=>a-b),f=r[g].map(x=>x[0]);console.log(`g ${g}: end gap median ${e[100]}, 90% under ${e[180]}, worst ${e[199]} ball widths; ${Math.min(...f)}-${Math.max(...f)} frames`)}

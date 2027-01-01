// node demo/page-test2.js : run the two-ball page's own code without a browser; gap between imagined and simulated balls at each setting.
const fs=require("fs"),d=__dirname+"/",html=fs.readFileSync(d+"two-balls.html","utf8"),els={};
const ctx=new Proxy({},{get:(t,k)=>k==="createImageData"?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):()=>{},set:()=>true});
const el=id=>els[id]??={value:0,style:{},listeners:{},addEventListener(n,f){this.listeners[n]=f},setAttribute(){},getContext:()=>ctx};
for(const m of html.matchAll(/<input type="range" id="(\w+)"[^>]*value="([^"]+)"/g))el(m[1]).value=+m[2];
global.document={getElementById:el,createElement:()=>el("tmp"+Math.random())};global.matchMedia=()=>({matches:false});global.requestAnimationFrame=()=>{};
const body=html.slice(html.lastIndexOf("<script>")+8,html.lastIndexOf("}</script>"));
const code=fs.readFileSync(d+"weights2.js","utf8")+"\n"+fs.readFileSync(d+"engine.js","utf8").replace(/if\(typeof module[^\n]*/g,"")+"\n"+body+"}";
const src=code.replace("let last=0;","globalThis.PAGE={start,tick,gap:()=>gap,t:()=>t,LOOK};let last=0;");new Function(src)();
const P=global.PAGE,med=a=>a.sort((x,y)=>x-y)[a.length>>1],S={ordinary:[.0006,.003,.02],attract:[-.001,0,0],"attract upside down":[-.001,-.004,.01],"upside down":[.0006,-.005,.02],"repel in honey":[.002,.001,.12],"air speeds up":[.0006,.003,-.02],"no forces":[0,0,0],"worst corner":[-.001,-.005,-.02]};
const n=+process.argv[2]||60;for(const[k,v]of Object.entries(S)){["q","g","d"].forEach((x,i)=>el(x).value=v[i]);const g={10:[],20:[],40:[]};for(let r=0;r<n;r++){P.start();for(let i=0;i<P.LOOK+40;i++){P.tick();const m=P.t()-P.LOOK;if(g[m])g[m].push(P.gap())}}console.log(k.padEnd(22),"median gap in ball widths after 10, 20, 40 imagined frames:",...Object.values(g).map(a=>med(a).toFixed(2)))}

// node demo/page-test.js : runs the page's own script with a stub page. 60 random throws per setting; the gap the page reports after 17, 41 and 97 imagined frames (ball widths)
const fs=require("fs"),d=__dirname+"/",els={},ctx=new Proxy({},{get:(t,k)=>k==="createImageData"?(w,h)=>({data:new Uint8ClampedArray(w*h*4)}):()=>{},set:()=>true}),val={g:"-0.004",d:"0.01"};
const mk=i=>({style:{},value:val[i]||"",h:{},addEventListener(e,f){this.h[e]=f},setAttribute(){},getContext:()=>ctx,textContent:""});
let loop,now=0;global.document={getElementById:i=>els[i]??=mk(i),createElement:mk};global.matchMedia=()=>({matches:false});global.requestAnimationFrame=f=>{loop=f};
const page=fs.readFileSync(d+"index.html","utf8"),js=page.slice(page.lastIndexOf("<script>")+8,page.lastIndexOf("</script>"));
new Function(fs.readFileSync(d+"engine.js","utf8").replace(/if\(typeof module.*/,"")+fs.readFileSync(d+"weights.js","utf8")+js)();
for(const[g,a,name]of[[.003,.02,"ordinary"],[-.004,.01,"upside down"],[-.005,.01,"full upside down"],[0,0,"floaty"],[.005,.12,"honey"],[.009,.02,"extra heavy"],[.003,-.02,"air speeds up"],[-.005,-.02,"worst corner"],[-.005,.12,"corner"],[.009,.12,"corner"]]){
  els.g.value=String(g);els.d.value=String(a);const r={17:[],41:[],97:[]};let short=0;
  for(let n=0;n<60;n++){els.next.onclick();let prev=0;for(let i=0;i<18+98;i++){now+=100;loop(now);const s=els.say.textContent,m=/over\. (\d+) frame.*(?:are ([\d.]+) ball|less than)/.exec(s);if(m){if(+m[1]<prev){short++;break}if(r[m[1]]&&+m[1]!==prev)r[m[1]].push(m[2]?+m[2]:.05);prev=+m[1]}}}
  const q=(k,p)=>{const v=r[k].sort((x,y)=>x-y);return v.length?v[Math.floor(v.length*p)]:"-"};console.log(`${name.padEnd(17)} g ${g} air ${a}: `+[17,41,97].map(k=>`${k}: median ${q(k,.5)}, 90% ${q(k,.9)}`).join(" | ")+(short?` | left the view early in ${short}/60`:""))}

const fs=require("fs"),{WorldModel}=require("./engine.js"),d=__dirname+"/";const meta=JSON.parse(fs.readFileSync(d+"meta.json")),b=fs.readFileSync(d+"weights.bin");
const m=new WorldModel(meta,b.buffer.slice(b.byteOffset,b.byteOffset+b.length)),t=JSON.parse(fs.readFileSync(d+"test.json"));
const zs=[];for(let i=0;i+2<t.frames.length;i++)zs.push(m.encode(t.frames.slice(i,i+3)));let c=m.infer(zs),e=0,z=zs[zs.length-1];
for(let i=0;i<c.length;i++)e=Math.max(e,Math.abs(c[i]-t.c[i]));console.log("code error",e);c=c.map((v,i)=>v-.01*meta.knob[i]);e=0;const s=Date.now();
for(const o of t.out){z=m.step(z,c);m.decode(z).forEach((v,i)=>e=Math.max(e,Math.abs(v-o[i])))}console.log("largest pixel error over 12 imagined frames",e,"| ms per frame",(Date.now()-s)/12);if(!(e<.01))process.exit(1);

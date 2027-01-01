// node demo/test.js : checks that engine.js gives the same answers as the PyTorch model
const fs=require("fs"),{WorldModel}=require("./engine.js"),d=__dirname+"/",meta=JSON.parse(fs.readFileSync(d+"meta.json")),b=fs.readFileSync(d+"weights.bin");
const m=new WorldModel(meta,b.buffer.slice(b.byteOffset,b.byteOffset+b.length)),t=JSON.parse(fs.readFileSync(d+"test.json"));
const k=t.frames.map(f=>m.see(f)),zs=[];for(let i=0;i+2<k.length;i++)zs.push(m.state(k[i],k[i+1],k[i+2]));
let c=m.infer(zs),e=0,z=zs[zs.length-1];c.forEach((v,i)=>e=Math.max(e,Math.abs(v-t.c[i])));const ce=e;c=c.map((v,i)=>v-.007*meta.knob[i]);e=0;const s=Date.now();
for(const o of t.out){z=m.step(z,c);m.decode(z).forEach((v,i)=>e=Math.max(e,Math.abs(v-o[i])))}
console.log(`code error ${ce.toExponential(1)} (size ${Math.max(...t.c.map(Math.abs)).toFixed(2)}), largest pixel error over ${t.out.length} imagined frames ${e.toExponential(1)}, ${((Date.now()-s)/t.out.length).toFixed(1)} ms per frame`);if(!(e<.01))process.exit(1);

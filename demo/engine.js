// Runs the trained world model in the browser. No libraries. Every picture labelled "imagined" comes from these functions.
const silu=x=>{for(let i=0;i<x.length;i++)x[i]=x[i]/(1+Math.exp(-x[i]));return x};
function linear(x,W,b){const o=b.length,n=x.length,y=new Float32Array(o);for(let i=0;i<o;i++){let s=b[i],k=i*n;for(let j=0;j<n;j++)s+=W[k+j]*x[j];y[i]=s}return y}
function conv(x,ci,S,W,b){const co=b.length,O=S/2,y=new Float32Array(co*O*O);           // kernel 4, stride 2, pad 1
  for(let c=0;c<co;c++)for(let r=0;r<O;r++)for(let q=0;q<O;q++){let s=b[c];for(let d=0;d<ci;d++)for(let i=0;i<4;i++){const R=2*r+i-1;if(R<0||R>=S)continue;for(let j=0;j<4;j++){const Q=2*q+j-1;if(Q<0||Q>=S)continue;s+=W[((c*ci+d)*4+i)*4+j]*x[(d*S+R)*S+Q]}}y[(c*O+r)*O+q]=s}return y}
function deconv(x,ci,S,W,b){const co=b.length,O=S*2,y=new Float32Array(co*O*O);for(let c=0;c<co;c++)y.fill(b[c],c*O*O,(c+1)*O*O);
  for(let d=0;d<ci;d++)for(let r=0;r<S;r++)for(let q=0;q<S;q++){const v=x[(d*S+r)*S+q];for(let c=0;c<co;c++)for(let i=0;i<4;i++){const R=2*r+i-1;if(R<0||R>=O)continue;for(let j=0;j<4;j++){const Q=2*q+j-1;if(Q<0||Q>=O)continue;y[(c*O+R)*O+Q]+=v*W[((d*co+c)*4+i)*4+j]}}}return y}
class WorldModel{
  constructor(meta,buf){this.m=meta;this.w={};for(const[k,o,n]of meta.tensors)this.w[k]=new Float32Array(buf,o*4,n)}
  seq(p,ids,x){ids.forEach((i,k)=>{x=linear(x,this.w[`${p}.${i}.weight`],this.w[`${p}.${i}.bias`]);if(k<ids.length-1)silu(x)});return x}
  encode(f3){const w=this.w;let x=new Float32Array(3*1024);f3.forEach((f,i)=>{for(let j=0;j<1024;j++)x[i*1024+j]=f[j]*2-1});   // three 32x32 frames -> state
    x=silu(conv(x,3,32,w["enc.0.weight"],w["enc.0.bias"]));x=silu(conv(x,24,16,w["enc.2.weight"],w["enc.2.bias"]));x=silu(conv(x,48,8,w["enc.4.weight"],w["enc.4.bias"]));return this.seq("enc",[7,9],x)}
  infer(zs){const K=this.m.K,c=new Float32Array(K),n=zs.length-1;for(let t=0;t<n;t++){const x=new Float32Array(2*this.m.D);x.set(zs[t]);for(let i=0;i<this.m.D;i++)x[this.m.D+i]=zs[t+1][i]-zs[t][i];const y=this.seq("code",[0,2,4],x);for(let i=0;i<K;i++)c[i]+=y[i]/n}
    for(let i=0;i<K;i++)c[i]=(c[i]-this.w["cn.running_mean"][i])/Math.sqrt(this.w["cn.running_var"][i]+1e-5);return c}
  step(z,c){const{D,K}=this.m,o=new Float32Array(z);if(this.m.kind==="concat"){const x=new Float32Array(D+K);x.set(z);x.set(c,D);const f=this.seq("pred",[0,2,4,6],x);for(let i=0;i<D;i++)o[i]+=f[i];return o}
    const f=this.seq("pred",[0,2,4,6],z);for(let i=0;i<D;i++){o[i]+=f[i];for(let k=0;k<K;k++)o[i]+=c[k]*f[(k+1)*D+i]}return o}
  decode(z){const w=this.w;let x=silu(linear(z,w["dec.0.weight"],w["dec.0.bias"]));x=silu(linear(x,w["dec.2.weight"],w["dec.2.bias"]));x=silu(deconv(x,64,4,w["dec.5.weight"],w["dec.5.bias"]));x=silu(deconv(x,48,8,w["dec.7.weight"],w["dec.7.bias"]));x=deconv(x,24,16,w["dec.9.weight"],w["dec.9.bias"]);for(let i=0;i<1024;i++)x[i]=1/(1+Math.exp(-x[i]));return x}
}
if(typeof module!=="undefined")module.exports={WorldModel};

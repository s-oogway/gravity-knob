// Runs the trained world model (world2.py) in the browser. No libraries, no physics formulas.
// Every picture labelled "imagined" comes from these functions.
const silu=x=>{for(let i=0;i<x.length;i++)x[i]=x[i]/(1+Math.exp(-x[i]));return x};
const relu=x=>{for(let i=0;i<x.length;i++)if(x[i]<0)x[i]=0;return x};
function linear(x,W,b){const o=b.length,n=x.length,y=new Float32Array(o);for(let i=0;i<o;i++){let s=b[i],k=i*n;for(let j=0;j<n;j++)s+=W[k+j]*x[j];y[i]=s}return y}
class WorldModel{
  constructor(meta,buf){this.m=meta;this.w={};for(const[k,o,n]of meta.tensors)this.w[k]=new Float32Array(buf,o*4,n);this.n=this.w["eye.g"]?2*this.w["eye.f.2.bias"].length:0}
  seq(p,ids,x,act=silu){ids.forEach((i,k)=>{x=linear(x,this.w[`${p}.${i}.weight`],this.w[`${p}.${i}.bias`]);if(k<ids.length-1)act(x)});return x}
  // one 32x32 frame -> where each learned feature is, on average (5x5 conv, 1x1 conv, softmax, mean position)
  see(f){const w=this.w,S=32,W=w["eye.f.0.weight"],b=w["eye.f.0.bias"],C=b.length,h=new Float32Array(C*S*S);
    for(let c=0;c<C;c++)for(let r=0;r<S;r++)for(let q=0;q<S;q++){let s=b[c];for(let i=0;i<5;i++){const R=r+i-2;if(R<0||R>=S)continue;for(let j=0;j<5;j++){const Q=q+j-2;if(Q<0||Q>=S)continue;s+=W[(c*5+i)*5+j]*(f[R*S+Q]*2-1)}}h[(c*S+r)*S+q]=s}
    silu(h);const V=w["eye.f.2.weight"],u=w["eye.f.2.bias"],M=u.length,T=Math.exp(w["eye.t"][0]),g=w["eye.g"],o=new Float32Array(2*M);
    for(let m=0;m<M;m++){const a=new Float64Array(S*S);let top=-1e9;for(let p=0;p<S*S;p++){let s=u[m];for(let c=0;c<C;c++)s+=V[m*C+c]*h[c*S*S+p];a[p]=s*T;if(a[p]>top)top=a[p]}
      let Z=0,x=0,y=0;for(let p=0;p<S*S;p++){const e=Math.exp(a[p]-top);Z+=e;x+=e*g[p%S];y+=e*g[(p/S)|0]}o[m]=x/Z*2-1;o[M+m]=y/Z*2-1}
    return o}
  // three consecutive looks -> state
  state(a,b,c){const{D}=this.m,n=this.n,P=this.w.P,mu=this.w.mu,z=new Float32Array(D);[a,b,c].forEach((k,t)=>{for(let j=0;j<n;j++){const v=k[j]-mu[t*n+j];for(let i=0;i<D;i++)z[i]+=v*P[(t*n+j)*D+i]}});return z}
  parts(z){let f=this.seq("pred",[0,2,4,6],z,relu);const B=this.w.B;if(B){const g=new Float32Array(f.length+B.length);g.set(f);g.set(B,f.length);f=g}for(let i=0;i<f.length;i++)f[i]*=.1;return f}
  // hidden physics of a clip: the least-squares c that best explains what the model's own default guess got wrong
  infer(zs){const{D,K}=this.m,A=[...Array(K)].map(()=>new Float64Array(K+1)),T=zs.length-1;
    for(let t=0;t<T;t++){const f=this.parts(zs[t]);for(let d=0;d<D;d++){const r=zs[t+1][d]-zs[t][d]-f[d];for(let i=0;i<K;i++){const a=f[(i+1)*D+d];for(let j=0;j<K;j++)A[i][j]+=a*f[(j+1)*D+d]/T;A[i][K]+=a*r/T}}}
    for(let i=0;i<K;i++)A[i][i]+=1e-6;
    for(let i=0;i<K;i++){const p=A[i][i];for(let j=0;j<=K;j++)A[i][j]/=p;for(let r=0;r<K;r++)if(r!==i){const e=A[r][i];for(let j=0;j<=K;j++)A[r][j]-=e*A[i][j]}}
    return A.map(r=>r[K])}
  step(z,c){const{D,K}=this.m,f=this.parts(z),o=new Float32Array(D);for(let i=0;i<D;i++){let s=z[i]+f[i];for(let k=0;k<K;k++)s+=c[k]*f[(k+1)*D+i];o[i]=s}return o}
  decode(z){const x=this.seq("pic",[0,2,4],z.slice(0,2));for(let i=0;i<x.length;i++)x[i]=1/(1+Math.exp(-x[i]));return x}
}
if(typeof module!=="undefined")module.exports={WorldModel};
// two balls: the same eye looks at each ball's colour channel, one physics net moves both (twoballs.py, "slots")
class TwoBallModel extends WorldModel{
  constructor(meta,buf){super({...meta,D:8},buf)}
  state(a,b,c){const D=4,n=this.n,P=this.w.P,mu=this.w.mu,z=new Float32Array(D);[a,b,c].forEach((k,t)=>{for(let j=0;j<n;j++){const v=k[j]-mu[t*n+j];for(let i=0;i<D;i++)z[i]+=v*P[(t*n+j)*D+i]}});return z}
  parts(z){let f=this.seq("pred",[0,2,4,6],z,relu);const S=this.w.S;if(S){const g=new Float32Array(f.length+S.length);g.set(f);g.set(S,f.length);f=g}for(let i=0;i<f.length;i++)f[i]*=.1;return f}
  draw(z,ball){return this.decode(z.slice(4*ball,4*ball+2))}
}
if(typeof module!=="undefined")module.exports={WorldModel,TwoBallModel};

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
// two balls that look the same, in one picture (twins.py): find both, follow each, then use the same physics net
function conv(x,ci,S,W,b,k,st,p){const co=b.length,O=Math.floor((S+2*p-k)/st)+1,y=new Float32Array(co*O*O);for(let c=0;c<co;c++)for(let r=0;r<O;r++)for(let q=0;q<O;q++){let s=b[c];for(let i=0;i<k;i++){const R=r*st+i-p;if(R<0||R>=S)continue;for(let j=0;j<k;j++){const Q=q*st+j-p;if(Q<0||Q>=S)continue;for(let d=0;d<ci;d++)s+=W[((c*ci+d)*k+i)*k+j]*x[(d*S+R)*S+Q]}}y[(c*O+r)*O+q]=s}return y}
class TwinModel extends TwoBallModel{
  // first guess: midpoint and gap, the gap with its angle doubled so that swapping the balls changes nothing
  guess(im){const w=(i,t)=>this.w[`pair.f.${i}.${t}`];let x=im.map(v=>v*2-1);x=silu(conv(x,1,32,w(0,"weight"),w(0,"bias"),5,2,2));x=silu(conv(x,32,16,w(2,"weight"),w(2,"bias"),3,2,1));x=silu(conv(x,64,8,w(4,"weight"),w(4,"bias"),3,2,1));x=linear(silu(linear(x,w(7,"weight"),w(7,"bias"))),w(9,"weight"),w(9,"bias"));
    const[mx,my,a,b]=x,r=Math.sqrt(a*a+b*b+1e-4),gx=Math.sqrt(Math.max(r+a,0)/2+1e-6),gy=Math.sqrt(Math.max(r-a,0)/2+1e-6)*(b<0?-1:1);return[mx+gx,my+gy,mx-gx,my-gy]}
  // the drawn ball and how each pixel changes as the place moves
  slope(y){let v=Float32Array.from(y),d=[Float32Array.of(1,0),Float32Array.of(0,1)];[0,2,4].forEach((i,k)=>{const W=this.w[`pic.${i}.weight`],b=this.w[`pic.${i}.bias`],o=new Float32Array(b.length);v=linear(v,W,b);d=d.map(t=>linear(t,W,o));for(let j=0;j<v.length;j++){const g=1/(1+Math.exp(-v[j])),h=k<2?g+v[j]*g*(1-g):g*(1-g);v[j]=k<2?v[j]*g:g;d[0][j]*=h;d[1][j]*=h}});return[v,d]}
  miss(y,im){const a=this.decode(y.slice(0,2)),b=this.decode(y.slice(2,4));let s=0;for(let i=0;i<1024;i++){const e=Math.max(a[i],b[i])-im[i];s+=e*e}return s}
  // then move both places until the redrawn picture matches
  spot(im){let y=this.guess(im),cur=this.miss(y,im),lam=1e-2;for(let n=0;n<8;n++){const[va,da]=this.slope(y.slice(0,2)),[vb,db]=this.slope(y.slice(2,4)),M=[0,1,2,3].map(()=>new Float64Array(5));for(let i=0;i<1024;i++){const top=va[i]>=vb[i],e=(top?va[i]:vb[i])-im[i],J=top?[da[0][i],da[1][i],0,0]:[0,0,db[0][i],db[1][i]];for(let p=0;p<4;p++)if(J[p]){for(let q=0;q<4;q++)M[p][q]+=J[p]*J[q];M[p][4]+=J[p]*e}}
      for(let p=0;p<4;p++)M[p][p]+=lam*(M[p][p]+1e-2);for(let i=0;i<4;i++){const p=M[i][i];for(let j=0;j<5;j++)M[i][j]/=p;for(let r=0;r<4;r++)if(r!==i){const e=M[r][i];for(let j=0;j<5;j++)M[r][j]-=e*M[i][j]}}
      const z=y.map((v,i)=>v-Math.max(-.5,Math.min(.5,M[i][4]))),k=this.miss(z,im);if(k<cur){const e=Math.max(...M.map(r=>Math.abs(r[4])));y=z;cur=k;lam*=.3;if(e<1e-4)break}else lam*=5;lam=Math.max(1e-5,Math.min(1e3,lam))}return y}
  // which is which: over the whole clip, the order with the smallest total change of speed
  follow(Y){const sw=(y,o)=>o?[y[2],y[3],y[0],y[1]]:y,c=(a,b,d)=>a.reduce((s,v,i)=>s+(d[i]-2*b[i]+v)**2,0);let best=[[0,0],[1e9,1e9]],back=[];for(let t=2;t<Y.length;t++){const nb=[[],[]],bk=[[],[]];for(const p of[0,1])for(const q of[0,1]){const e=[0,1].map(o=>best[o][p]+c(sw(Y[t-2],o),sw(Y[t-1],p),sw(Y[t],q)));bk[p][q]=e[0]<=e[1]?0:1;nb[p][q]=Math.min(...e)}best=nb;back.push(bk)}
    let k=[0,0];for(const p of[0,1])for(const q of[0,1])if(best[p][q]<best[k[0]][k[1]])k=[p,q];const o=[k[1],k[0]];for(let i=back.length-1;i>=0;i--)o.push(back[i][o[o.length-1]][o[o.length-2]]);o.reverse();return Y.map((y,t)=>sw(y,o[t]))}
  states(Y){const P=this.w.P,n=P.length/12,sc=[0,1].map(i=>{let a=0,b=0;for(let j=2*n;j<3*n;j++){a+=P[j*4+2+i]**2;b+=P[j*4+i]**2}return Math.sqrt(a/b)});Y=this.follow(Y);return Y.slice(2).map((y,t)=>Float32Array.from([0,1].flatMap(b=>[y[2*b],y[2*b+1],(y[2*b]-Y[t+1][2*b])*sc[0],(y[2*b+1]-Y[t+1][2*b+1])*sc[1]])))}
}
if(typeof module!=="undefined")module.exports={WorldModel,TwoBallModel,TwinModel};

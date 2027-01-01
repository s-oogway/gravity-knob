"""python export8.py runs6/grow_11.pt : look-alike page data, demo/weights3.js, and a check file"""
import base64,numpy as np; from evaluate6 import *; import twins
m,k=twins.load_twin(sys.argv[1]); m.align=False; pa,_,ha=throws2(4000,10**6); ca,ha=m.infer(m.see(pa)).cpu(),ha.cpu(); sd=ha.std(0); A=lin((ha-ha.mean(0))/sd,ca)[:3]/sd[:,None]; read=lin(ca,ha); Ts=[]; B=[]; o=0
for n,t in m.state_dict().items():
    if n.startswith("one.eye") or n.startswith("one.pred") or n in("cm","cs"): continue
    a=t.float().cpu().numpy().ravel(); Ts.append([n.replace("one.",""),o,a.size]); B.append(a); o+=a.size
b=np.concatenate(B); meta=dict(kind=m.kind,seed=k["seed"],K=m.K,turn=A.tolist(),read=read.tolist(),tensors=Ts); h=b.copy(); h[np.abs(h)<6.2e-5]=0
open("demo/weights3.js","w").write("const MODEL="+json.dumps(dict(meta=meta,b64=base64.b64encode(h.astype("<f2").tobytes()).decode(),facts=json.load(open("demo/facts3.json"))),ensure_ascii=False)+";")
out=[]
for s in range(5,11):
    pos,_,ph=throws2(1,s)
    with torch.no_grad(): z=m.see(pos); c=m.infer(z); c2=c-.0015*A[2].to(dev); w=m.roll(z[:,-1],c2,12)
    out.append(dict(pos=pos[0].tolist(),start=z[0].tolist(),z=w[0].tolist()))
json.dump(out,open("demo/test3.json","w")); print(o,"numbers exported",h.size*2/1e6,"MB")

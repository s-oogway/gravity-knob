"""python export7.py runs5/slots_1.pt : two-ball page data, demo/weights2.js, and a check file"""
import json,base64,numpy as np; from evaluate6 import *
m,k=load2(sys.argv[1]); pa,_,ha=throws2(4000,10**6); ca,ha=m.infer(m.see(pa)).cpu(),ha.cpu(); sd=ha.std(0); A=lin((ha-ha.mean(0))/sd,ca)[:3]/sd[:,None]; read=lin(ca,ha); Ts=[]; B=[]; o=0
for n,t in m.state_dict().items():
    if "eye.dec" in n: continue
    a=t.float().cpu().numpy().ravel(); Ts.append([n.replace("one.pred","unused").replace("one.",""),o,a.size]) if "one.pred" not in n else None
    if "one.pred" in n: continue
    B.append(a); o+=a.size
b=np.concatenate(B); meta=dict(kind=m.kind,seed=k["seed"],K=m.K,turn=A.tolist(),read=read.tolist(),tensors=Ts); h=b.copy(); h[np.abs(h)<6.2e-5]=0
open("demo/weights2.js","w").write("const MODEL="+json.dumps(dict(meta=meta,b64=base64.b64encode(h.astype("<f2").tobytes()).decode(),facts=json.load(open("demo/facts2.json"))),ensure_ascii=False)+";")
pos,_,ph=throws2(1,5)
with torch.no_grad(): z=m.see(pos); c=m.infer(z); c2=c-.0015*A[2].to(dev); w=m.roll(z[:,-1],c2,12); pics=torch.sigmoid(torch.stack([m.one.decode(w[...,:4]),m.one.decode(w[...,4:])],2))
json.dump(dict(pos=pos[0].tolist(),c=c[0].tolist(),z=w[0].tolist(),pic=pics[0,-1].flatten(1).tolist()),open("demo/test2.json","w")); print(o,"numbers exported",h.size*2/1e6,"MB")

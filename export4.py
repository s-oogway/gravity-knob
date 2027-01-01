"""python export4.py runs4/X.pt : demo/weights.js etc. for the two-knob page"""
import json,base64,numpy as np; from evaluate4 import *
m,k=load(sys.argv[1]); _,_,pa,_,c=watch(m,4000,10**6); c,pa=c.cpu(),pa.cpu(); sd=pa.std(0); A=lin((pa-pa.mean(0))/sd,c); read=lin(c,pa); Ts=[]; B=[]; o=0
for n,t in m.state_dict().items():
    if n.startswith("eye.dec"): continue
    a=t.float().cpu().numpy().ravel(); Ts.append([n,o,a.size]); B.append(a); o+=a.size
b=np.concatenate(B); b.astype("<f4").tofile("demo/weights.bin"); meta=dict(kind=m.kind,seed=k["seed"],D=4,K=m.K,knob=(A[0]/sd[0]).tolist(),air=(A[1]/sd[1]).tolist(),read=read.tolist(),tensors=Ts); json.dump(meta,open("demo/meta.json","w"))
h=b.copy(); h[np.abs(h)<6.2e-5]=0; open("demo/weights.js","w").write("const MODEL="+json.dumps(dict(meta=meta,b64=base64.b64encode(h.astype("<f2").tobytes()).decode(),facts=json.load(open("demo/facts.json"))),ensure_ascii=False)+";")
pos,_,ph=throws(1,5); im=render(pos)
with torch.no_grad(): z=m.encode(im); c=m.infer(z); out=torch.sigmoid(m.decode(m.roll(z[:,-1],c-.007*(A[0]/sd[0]).to(dev),12)))
json.dump(dict(frames=im[0].flatten(1).tolist(),c=c[0].tolist(),out=out[0].flatten(1).tolist()),open("demo/test.json","w")); print(o,"numbers exported")

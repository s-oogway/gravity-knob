"""python export3.py runs3/X.pt facts.json : writes demo/weights.js (half precision, for the page) plus weights.bin, meta.json and test.json (full precision, for demo/test.js)"""
import json,base64,numpy as np; from evaluate3 import *
f=sys.argv[1]; m,k=load(f); knob,read=knob_of(m); Ts=[]; B=[]; o=0
for n,t in m.state_dict().items():
    if n.startswith("eye.dec"): continue
    a=t.float().cpu().numpy().ravel(); Ts.append([n,o,a.size]); B.append(a); o+=a.size
b=np.concatenate(B); b.astype("<f4").tofile("demo/weights.bin"); meta=dict(kind=m.kind,seed=k["seed"],D=4,K=m.K,knob=knob.tolist(),read=read.tolist(),tensors=Ts); json.dump(meta,open("demo/meta.json","w"))
h=b.copy(); h[np.abs(h)<6.2e-5]=0; open("demo/weights.js","w").write("const MODEL="+json.dumps(dict(meta=meta,b64=base64.b64encode(h.astype("<f2").tobytes()).decode(),dream=24,facts=json.load(open(sys.argv[2])) if len(sys.argv)>2 else []))+";")
pos,_,ph=throws(1,5); im=render(pos)
with torch.no_grad(): z=m.encode(im); c=m.infer(z); out=torch.sigmoid(m.decode(m.roll(z[:,-1],c-.007*knob.to(dev),12)))
json.dump(dict(frames=im[0].flatten(1).tolist(),c=c[0].tolist(),out=out[0].flatten(1).tolist()),open("demo/test.json","w")); print(o,"numbers exported")

"""python export.py runs/linear_0.pt : writes demo/weights.bin, demo/meta.json and a test case for engine.js"""
import sys,json,numpy as np; from evaluate import *
f=sys.argv[1]; r,knob=run(f); m,k=load(f); T=[]; B=[]; o=0
for n,t in m.state_dict().items():
    if "num_batches" in n: continue
    a=t.float().cpu().numpy().ravel(); T.append([n,o,a.size]); B.append(a); o+=a.size
np.concatenate(B).astype("<f4").tofile("demo/weights.bin"); json.dump(dict(kind=m.kind,D=D,K=K,CTX=CTX,knob=knob.tolist(),tensors=T),open("demo/meta.json","w"))
torch.manual_seed(5); ph=sample_phys(1,dev); pos,_=simulate(*sample_start(1,dev),ph,CTX+3); im=render(pos)
with torch.no_grad():
    z=m.encode(im); c=m.infer(z); zz=m.roll(z[:,-1],c-.01*knob.to(dev),12); out=torch.sigmoid(m.decode(zz))
json.dump(dict(frames=im[0].flatten(1).tolist(),c=c[0].tolist(),out=out[0].flatten(1).tolist()),open("demo/test.json","w")); print(o,"parameters")

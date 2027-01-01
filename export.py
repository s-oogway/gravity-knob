"""python export.py runs2/places1_solve_0.pt : writes demo/weights.bin, demo/meta.json and a test case for engine.js ("solve" models with a places eye)"""
import sys,json,numpy as np; from evaluate2 import *
f=sys.argv[1]; r,knob=run(f); m,k=load(f); T=[]; B=[]; o=0
for n,t in m.state_dict().items(): a=t.float().cpu().numpy().ravel(); T.append([n,o,a.size]); B.append(a); o+=a.size
c,ph=codes(m,4000,10**6); read=lin(c.cpu(),ph.cpu())                     # code -> g, drag, bounciness, for the page's "I think gravity is" readout
np.concatenate(B).astype("<f4").tofile("demo/weights.bin"); json.dump(dict(kind=m.kind,D=D,K=m.K,CTX=CTX,knob=knob.tolist(),read=read.tolist(),r2=r["r2"],sweep=r["sweep"],tensors=T),open("demo/meta.json","w"))
torch.manual_seed(5); ph=sample_phys(1,dev); pos,_=simulate(*sample_start(1,dev),ph,CTX+3); im=render(pos)
with torch.no_grad(): z=m.encode(im); c=m.infer(z); out=torch.sigmoid(m.decode(m.roll(z[:,-1],c-.01*knob.to(dev),12)))
json.dump(dict(frames=im[0].flatten(1).tolist(),c=c[0].tolist(),out=out[0].flatten(1).tolist()),open("demo/test.json","w")); print(o,"numbers exported")

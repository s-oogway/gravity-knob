"""Is gravity stored in the single state z (not only in the code)? Small MLP readout, trained on some videos, scored on others."""
import sys; from evaluate import *
def probe(x,y,xt,yt,steps=1500):
    torch.manual_seed(0); net=mlp(x.shape[1],256,1).to(dev); o=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3); mu,sd=x.mean(0),x.std(0)+1e-6; m0,s0=y.mean(),y.std()
    for i in range(steps):
        j=torch.randint(0,len(x),(1024,),device=dev); l=((net((x[j]-mu)/sd)[:,0]-(y[j]-m0)/s0)**2).mean(); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): p=net((xt-mu)/sd)[:,0]*s0+m0
    return r2(yt[:,None],p[:,None]).item()
for f in sys.argv[1:]:
    m,k=load(f); torch.manual_seed(77); ph=sample_phys(6000,dev); pos,hit=simulate(*sample_start(6000,dev),ph,CTX+3)
    with torch.no_grad(): z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); c=torch.cat([m.infer(q) for q in z.split(500)])
    free=~hit[:,-4:].any(1); g=ph[:,0]; zl=z[:,-1]; a=torch.arange(6000,device=dev)<4500; tr,te=a&free,(~a)&free
    print(f"{k['kind']:9s} g readable from ONE state z: R2 {probe(zl[tr],g[tr],zl[te],g[te]):.3f}   from the code c: R2 {probe(c[tr],g[tr],c[te],g[te]):.3f}",flush=True)

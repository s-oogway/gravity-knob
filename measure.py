"""Show the model clips from worlds it never trained on and read the forces off its code. python measure.py model.pt ...   The readout is fitted on 4,000 clips inside the training range."""
from evaluate6 import *
def world(n,seed,**ch):
    _,_,ph=throws2(n,seed); p0=throws2(n,seed)[0][:,0]; ph=ph.clone()
    for a,v in ch.items(): i=NAMES.index(a); ph[:,i]=v if not isinstance(v,tuple) else torch.rand(n,device=dev)*(v[1]-v[0])+v[0]
    torch.manual_seed(seed+1); v=(torch.rand(n,2,2,device=dev)*2-1)*.06; return fly2(p0,v,ph,T)[0],ph
@torch.no_grad()
def go(f):
    m,k=load_any(f)
    if hasattr(m,"align"): m.align=False
    pa,_,ha=throws2(4000,TEST); read=lin(m.infer(m.see(pa)).cpu(),ha.cpu()); print(f"\n{f}")
    for tag,ch,i in (("charge inside the range",{},2),("charge -0.001",dict(q=-.001),2),("charge -0.0005",dict(q=-.0005),2),("charge 0",dict(q=0.),2),("charge anywhere -0.001 to 0.001",dict(q=(-.001,.001)),2),("gravity -0.005",dict(g=-.005),0),("gravity anywhere -0.005 to 0.005",dict(g=(-.005,.005)),0),("charge -0.001 and gravity -0.005: charge",dict(q=-.001,g=-.005),2),("charge -0.001 and gravity -0.005: gravity",dict(q=-.001,g=-.005),0)):
        pos,ph=world(2000,9000001,**ch); e=(one(m.infer(m.see(pos)).cpu())@read)[:,i]; y=ph[:,i].cpu(); spread=y.std()>1e-7
        print(f"  {tag:42s} true mean {y.mean():+.5f} read mean {e.mean():+.5f} median {e.median():+.5f} middle 90% {e.kthvalue(100)[0]:+.5f} to {e.kthvalue(1900)[0]:+.5f}"+(f" R2 {1-((y-e)**2).sum()/((y-y.mean())**2).sum():.3f}" if spread else "")+(f" right sign {(e.sign()==y.sign()).float().mean():.1%}" if y.abs().min()>0 else ""),flush=True)
for f in sys.argv[1:]: go(f)

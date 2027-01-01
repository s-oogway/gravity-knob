"""Can the eye find and follow look-alike balls in clips unlike its training clips? python seecheck.py seed ...   True places are used for reporting only."""
from twins import *; import twins as W
def clips(q,n=2000): _,_,ph=throws2(n,8000001); p0=throws2(n,8000001)[0][:,0]; ph=ph.clone(); ph[:,2]=q if q is not None else ph[:,2]; torch.manual_seed(8000002); v=(torch.rand(n,2,2,device=dev)*2-1)*.06; return fly2(p0,v,ph,T)[0]
def other(pos): a,b=render(pos[...,0,:]),render(pos[...,1,:]); return 1-(1-a)*(1-b)
@torch.no_grad()
def rep(m,pos,tag,draw=both):
    y=torch.cat([m.spot(draw(q)) for q in pos.split(1000)]); d=lambda a,b:(a-b).norm(dim=-1); p=pos[:,2:]; gap=d(p[:,:,0],p[:,:,1]); line=[]
    for name,f in (("whole clip",follow),("straight line",lambda y:greedy(y,1)),("nearest",lambda y:greedy(y,0)),("none",lambda y:y)):
        w=m.where(m.to_state(f(y))); o=d(w.flip(2),p).sum(-1)<d(w,p).sum(-1); line.append(f"{name} {(o!=o[:,-1:]).any(1).float().mean().item():.2%}")
        if name=="whole clip": e=torch.where(o[...,None],d(w.flip(2),p),d(w,p)); near=gap<.18
    print(f"  {tag:34s} place error median {e.median().item():.5f}, mean when overlapping {e[near].mean().item():.5f} ({near.float().mean().item():.0%} of frames), otherwise {e[~near].mean().item():.5f} | mixed up: "+", ".join(line),flush=True)
for s in map(int,sys.argv[1:]):
    m=W.load_twin(f"runs6/grow_{s}.pt")[0]; m.align=False; print(f"seed {s}"); rep(m,clips(None),"repel, as in training"); rep(m,clips(0.),"no force"); rep(m,clips(-.001),"attract"); rep(m,clips(None),"repel, overlap drawn another way",other); rep(m,clips(-.001),"attract, overlap drawn another way",other)

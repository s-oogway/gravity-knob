"""The soft box: a ball between cushions, hidden gravity and drag. python softbox.py seed steps kind [kind ...]   Writes runs4/."""
import openair as O; from openair import *
CUSH,SPRING,VMAX=.20,.6,.09
def fly(p,v,ph,n):
    h=1/SUB; out=[p]; vs=[v]; lo,hi=R+CUSH,1-R-CUSH
    for _ in range(n-1):
        for _ in range(SUB):
            a=SPRING*((lo-p).clamp_min(0)-(p-hi).clamp_min(0)); a=torch.stack([a[:,0],a[:,1]+ph[:,0]],1); v=v*(1-ph[:,1:2]*h)+a*h; p=p+v*h
        out.append(p); vs.append(v)
    return torch.stack(out,1),torch.stack(vs,1)
def free(pos): return ((pos>R+CUSH)&(pos<1-R-CUSH)).all(-1)
def throws(n,seed,frames=T):
    torch.manual_seed(seed); ph=torch.stack([torch.rand(n,device=dev)*(b-a)+a for a,b in TRAIN.values()],1); p=torch.rand(n,2,device=dev)*(1-2*R)+R; v=(torch.rand(n,2,device=dev)*2-1)*VMAX
    pos,vs=fly(p,v,ph,frames); return pos,vs,ph
if __name__=="__main__":
    seed,steps=int(sys.argv[1]),int(sys.argv[2]); out=os.environ.get("OUT","runs4"); os.makedirs(out,exist_ok=True); ep=f"runs3/eye_{seed}.pt"
    eye=Eye("places").to(dev); eye.load_state_dict(torch.load(ep,map_location=dev)); eye.eval().requires_grad_(False)   # same eye as open air: it only ever sees single pictures of a ball
    pos,_,ph=throws(40000,seed+50); base=World("solve",eye).to(dev); k=torch.cat([base.look(render(q)) for q in pos.split(128)]); base.fit_state(k[:10000])
    for kind in sys.argv[3:]:
        torch.manual_seed(seed); m=World(kind,eye,int(os.environ.get("CODE",3))).to(dev); m.mu.copy_(base.mu); m.P.copy_(base.P); m.pic.load_state_dict(base.pic.state_dict()); O.train(m,torch.cat([m.state(q) for q in k.split(5000)]).detach(),seed,steps,ph)
        torch.save(dict(kind=kind,K=m.K,seed=seed,state=m.state_dict(),log=m.log,spec=base.spec),f"{out}/{kind}_{seed}.pt")

# the gravity knob's push per unit g at many states, as a share of the true push (from the simulator). One ball.
from evaluate4 import *
@torch.no_grad()
def go(f):
    m,k=load(f); _,_,pa,_,ca=watch(m,4000,10**6); ca,pa=ca.cpu(),pa.cpu(); sd=pa.std(0); kg=(lin((pa-pa.mean(0))/sd,ca)[0]/sd[0]).to(dev)
    pos,vs,ph=throws(4000,9); i=torch.randint(3,T-1,(4000,),device=dev); j=torch.arange(4000,device=dev); p,v=pos[j,i],vs[j,i]; z=m.encode(render(torch.stack([pos[j,i-2],pos[j,i-1],p],1)))[:,-1]
    _,F_=m.parts(z); push=(kg[:,None]*F_).sum(-2)                                   # model: change of next state per unit g
    h=.002; a,b=ph.clone(),ph.clone(); a[:,0]+=h; b[:,0]-=h; x=[fly(p,v,q,2)[0][:,1] for q in (a,b)]; k3=lambda y: m.encode(render(torch.stack([pos[j,i-1],p,y],1)))[:,-1]
    true=(k3(x[0])-k3(x[1]))/(2*h); d=true.mean(0); d=d/d.norm(); s=((push@d)/(true@d).mean()).cpu(); t=((true@d)/(true@d).mean()).cpu(); y,vy,vx,sp=p[:,1].cpu(),v[:,1].cpu(),v[:,0].cpu(),v.norm(dim=-1).cpu(); fr=free(p).cpu()
    print(f"\n{f}: push share overall {s.mean():.2f} (spread {s.std():.2f}), true spread {t.std():.2f}; free flight {s[fr].mean():.2f} (true {t[fr].mean():.2f}), in cushions {s[~fr].mean():.2f} (true {t[~fr].mean():.2f})")
    for n,q,e in (("height from top",y,[.09,.2,.29,.4,.5,.6,.71,.8,.91]),("vertical speed (down +)",vy,[-.1,-.06,-.03,-.01,.01,.03,.06,.1]),("sideways speed",vx.abs(),[0,.02,.04,.06,.1])): print(f"  {n}: "+"  ".join(f"[{a:.2f},{b:.2f}) {s[(q>=a)&(q<b)].mean():.2f}" for a,b in zip(e,e[1:])))
    other=push-(push@d)[:,None]*d; print("  sideways/other push, rms share",(other.norm(dim=-1)/(true@d).mean()).pow(2).mean().sqrt().item())
for f in sys.argv[1:]: go(f)

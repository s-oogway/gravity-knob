"""Ball in a box with hidden gravity, drag and bounciness. Units: box side = 1, time = frames. y points DOWN, so g > 0 is normal gravity."""
import torch
R=0.11; SUB=8; TRAIN=dict(g=(.004,.016),d=(0.,.04),e=(.6,1.))
def sample_phys(n,dev,rng=TRAIN):
    return torch.stack([torch.rand(n,device=dev)*(b-a)+a for a,b in (rng["g"],rng["d"],rng["e"])],1)
def sample_start(n,dev,vmax=.06):
    return torch.rand(n,2,device=dev)*(1-2*R)+R,(torch.rand(n,2,device=dev)*2-1)*vmax
def simulate(p,v,phys,T):
    g,d,e=(phys[:,i] for i in range(3)); out=[p]; hit=[torch.zeros(len(p),dtype=torch.bool,device=p.device)]; h=1/SUB; p,v=p.clone(),v.clone()
    for _ in range(T-1):
        ht=torch.zeros_like(hit[0])
        for _ in range(SUB):
            v=v*(1-d[:,None]*h); v=torch.stack([v[:,0],v[:,1]+g*h],1); p=p+v*h
            lo,hi=p<R,p>1-R; b=lo|hi; p=torch.where(lo,2*R-p,torch.where(hi,2*(1-R)-p,p)); v=torch.where(b,-v*e[:,None],v); ht|=b.any(1)
        out.append(p); hit.append(ht)
    return torch.stack(out,1),torch.stack(hit,1)
def render(pos,S=32):
    c=(torch.arange(S,device=pos.device)+.5)/S; yy,xx=torch.meshgrid(c,c,indexing="ij")
    r=((xx-pos[...,0,None,None])**2+(yy-pos[...,1,None,None])**2).sqrt()
    return torch.sigmoid((R-r)*S*2)
def centre(img):
    S=img.shape[-1]; c=(torch.arange(S,device=img.device)+.5)/S; w=img.clamp(0,1)**2; m=w.sum((-1,-2)).clamp_min(1e-6)
    return torch.stack([(w*c).sum((-1,-2))/m,(w*c[:,None]).sum((-1,-2))/m],-1)

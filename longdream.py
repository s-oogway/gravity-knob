"""Does a dream stay sane for a long time? 600 imagined frames, gravity flipped every 60. python longdream.py a.pt ..."""
from evaluate4 import *
@torch.no_grad()
def go(f):
    m,_=load(f); knob,read=knob_of(m); pos,vs,ph,z,c=watch(m,200,77); gh=(one(c.cpu())@read)[:,:1].to(dev); q=ph.clone(); s=z[:,-1]; p,v=pos[:,-1],vs[:,-1]; E=[]; W=[]
    for b in range(10):
        g=-.004 if b%2==0 else .004; q[:,0]=g; t,u=fly(p,v,q,61); p,v=t[:,-1],u[:,-1]; y=[]
        for _ in range(60): s=m.step(s,c+(g-gh)*knob.to(dev)); y.append(centre(torch.nan_to_num(torch.sigmoid(m.decode(s)))))
        y=torch.stack(y,1); E.append((y-t[:,1:]).norm(dim=-1).mean().item()); W.append((1-y[...,1].mean().item(),1-t[:,1:,1].mean().item(),y[:,1:].sub(y[:,:-1]).norm(dim=-1).mean().item(),t[:,1:].sub(t[:,:-1]).norm(dim=-1).mean().item()))
    print(f"\n{f}: blocks of 60 frames, gravity -0.004 then +0.004, and so on"); [print(f"  {i}: gap {e:.3f} | height {w[0]:.2f} true {w[1]:.2f} | speed {w[2]:.4f} true {w[3]:.4f}") for i,(e,w) in enumerate(zip(E,W))]
if __name__=="__main__":
    for f in sys.argv[1:]: go(f)

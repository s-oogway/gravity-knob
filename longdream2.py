"""600 imagined frames with two balls: do they stay in the box and keep the right average distance? python longdream2.py model.pt ..."""
from evaluate6 import *
@torch.no_grad()
def go(f,n=200,L=600):
    m,k=load2(f); pa,_,ha=throws2(4000,TEST); ca,ha=m.infer(m.see(pa),ha).cpu(),ha.cpu(); sd=ha.std(0); A=(lin((ha-ha.mean(0))/sd,ca)[:3]/sd[:,None]).to(dev); read=lin(ca,ha)
    pos,vs,ph=throws2(n,TEST+9); z=m.see(pos)[:,-1]; c=m.infer(m.see(pos),ph); est=(one(c.cpu())@read).to(dev); print("\n"+f)
    for name,t in (("attract, no gravity or air",(0.,0.,-.001)),("attract, upside down, a little air",(-.004,.01,-.001)),("ordinary",(.003,.02,.0006))):
        q=torch.tensor(t,device=dev).expand(n,3); true=fly2(pos[:,-1],vs[:,-1],q,L+1)[0][:,1:]; w=m.where(m.roll(z,c+(q-est)@A,L)); far=lambda x:(x[:,:,0]-x[:,:,1]).norm(dim=-1)
        for a,b in ((0,60),(60,200),(200,600)): print(f"  {name:36s} frames {a:3d}-{b:3d}: distance between balls {far(w)[:,a:b].mean():.3f} true {far(true)[:,a:b].mean():.3f} | mean height {w[:,a:b,:,1].mean():.3f} true {true[:,a:b,:,1].mean():.3f} | outside box {((w[:,a:b]<0)|(w[:,a:b]>1)).any(-1).float().mean():.1%} | no ball drawn {(w[:,a:b]==.5).all(-1).float().mean():.1%}",flush=True)
for f in sys.argv[1:]: go(f)

"""Two balls: turn gravity, drag, charge. python evaluate6.py out.json label=model.pt ..."""
import json; from twoballs import *; from evaluate3 import one,lin
L=6; TESTS=[("attract",dict(q=-.001)),("weak attract",dict(q=-.0005)),("no charge",dict(q=0.)),("double charge",dict(q=.002)),("upside down",dict(g=-.005)),("thick air",dict(d=.08)),("attract + upside down",dict(q=-.001,g=-.005)),("ordinary",dict(g=.003,d=.02,q=.0006))]
def second(y): t=torch.arange(y.shape[1]).float(); X=torch.stack([torch.ones_like(t),t,t*t/2],1); return torch.linalg.lstsq(X.expand(len(y),-1,3),y[...,None]).solution[:,2,0]
@torch.no_grad()
def go(f,n=1000):
    m,k=load2(f); pa,_,ha=throws2(4000,10**6); ca,ha=m.infer(m.see(pa)).cpu(),ha.cpu(); sd=ha.std(0); A=(lin((ha-ha.mean(0))/sd,ca)[:3]/sd[:,None]).to(dev); read=lin(ca,ha)
    pos,vs,ph=throws2(n,10**6+1); z=m.see(pos); c=m.infer(z); est=(one(c.cpu())@read).to(dev); y=ph.cpu(); r2=(1-((y-est.cpu())**2).sum(0)/((y-y.mean(0))**2).sum(0)).tolist(); out=dict(kind=k["kind"],seed=k["seed"],r2=r2,tests={})
    off=m.where(m.roll(z[:,-1],c,20))
    for name,ch in TESTS:
        q,tg=ph.clone(),est.clone()
        for a,v in ch.items(): i=NAMES.index(a); q[:,i]=v; tg[:,i]=v
        true=fly2(pos[:,-1],vs[:,-1],q,21)[0][:,1:]; w=m.where(m.roll(z[:,-1],c+(tg-est)@A,20)); r=dict(err=(w-true).norm(dim=-1).mean().item(),off=(off-true).norm(dim=-1).mean().item())
        ok=free(true[:,:L].flatten(2,2)).flatten(1).all(1)
        if "q" in ch:                                # acceleration along the line between the balls, first 6 frames, balls 0.15 to 0.5 apart
            s=pos[:,-1,0]-pos[:,-1,1]; dist=s.norm(dim=-1); ok=ok&(dist>.15)&(dist<.5); u=(s/dist[:,None])[:,None]; a,b=[second(((x[:,:L,0]-x[:,:L,1])*u).sum(-1)[ok].cpu()) for x in (w,true)]; r.update(rel=a.median().item(),rel_true=b.median().item())
        if "g" in ch: a,b=[second(x[:,:L,:,1].mean(2)[ok].cpu()) for x in (w,true)]; r.update(pull=a.median().item(),pull_true=b.median().item())
        r["n"]=int(ok.sum()); out["tests"][name]=r
    return out
if __name__=="__main__":
    R=[]
    for x in sys.argv[2:]:
        lab,f=x.split("=",1); r=go(f); r["label"]=lab; R.append(r); print(f"\n{lab} s{r['seed']} R2 gravity {r['r2'][0]:.2f} drag {r['r2'][1]:.2f} charge {r['r2'][2]:.2f}")
        for k,v in r["tests"].items(): print(f"   {k:22s} error {v['err']:.3f} (untouched {v['off']:.3f})"+(f"  toward each other {-v['rel']:+.4f} true {-v['rel_true']:+.4f}" if "rel" in v else "")+(f"  pull {v['pull']:+.4f} true {v['pull_true']:+.4f}" if "pull" in v else "")+f"  n={v['n']}",flush=True)
        json.dump(R,open(sys.argv[1],"w"),indent=1)

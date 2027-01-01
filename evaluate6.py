"""Two balls: turn gravity, drag, charge. python evaluate6.py out.json label=model.pt ..."""
import json; from twoballs import *; from evaluate3 import one,lin
HALF=float(os.environ.get("HALF",.5)); TEST=int(os.environ.get("TEST",10**6)); L=6; TESTS=[("attract",dict(q=-.001)),("weak attract",dict(q=-.0005)),("no charge",dict(q=0.)),("double charge",dict(q=.002)),("upside down",dict(g=-.005)),("thick air",dict(d=.08)),("attract + upside down",dict(q=-.001,g=-.005)),("ordinary",dict(g=.003,d=.02,q=.0006))]
def second(y): t=torch.arange(y.shape[1]).float(); X=torch.stack([torch.ones_like(t),t,t*t/2],1); return torch.linalg.lstsq(X.expand(len(y),-1,3),y[...,None]).solution[:,2,0]
def load_any(f):
    if not any(x.startswith("pair.") for x in torch.load(f,map_location="cpu")["state"]): return load2(f)
    import twins; return twins.load_twin(f)
@torch.no_grad()
def go(f,n=1000):
    m,k=load_any(f); pa,_,ha=throws2(4000,TEST); ca,ha=m.infer(m.see(pa),ha).cpu(),ha.cpu(); sd=ha.std(0); A=(lin((ha-ha.mean(0))/sd,ca)[:3]/sd[:,None]).to(dev); read=lin(ca,ha)
    pos,vs,ph=throws2(n,TEST+1); z=m.see(pos); c=m.infer(z,ph); est=(one(c.cpu())@read).to(dev); y=ph.cpu(); r2=(1-((y-est.cpu())**2).sum(0)/((y-y.mean(0))**2).sum(0)).tolist(); out=dict(kind=k["kind"],seed=k["seed"],r2=r2,tests={})
    def sync(z,c,c2): e=m.step(z,c2)-m.step(z,c); k=torch.tensor([0,0,1,1]*2,device=dev); return z-HALF*e*k     # half-push fix, see Log 00:32
    off=m.where(m.roll(z[:,-1],c,20))
    for name,ch in TESTS:
        q,tg=ph.clone(),est.clone()
        for a,v in ch.items(): i=NAMES.index(a); q[:,i]=v; tg[:,i]=v
        true=fly2(pos[:,-1],vs[:,-1],q,21)[0][:,1:]; w=m.where(m.roll(sync(z[:,-1],c,c+(tg-est)@A),c+(tg-est)@A,20)); r=dict(err=(w-true).norm(dim=-1).mean().item(),off=(off-true).norm(dim=-1).mean().item())
        if name=="attract": near=(true[:,:,0]-true[:,:,1]).norm(dim=-1).min(1)[0]<.15; d=(w-true).norm(dim=-1).mean((1,2)); r.update(err_near=d[near].mean().item(),err_far=d[~near].mean().item(),near=near.float().mean().item())
        out["tests"][name]=r
    # paired force tests on 500 clips whose balls are clear of the cushions: slope of imagined on true acceleration over 4 frames
    (P,V,H)=POOL; z=m.see(P); c=m.infer(z,H); est=(one(c.cpu())@read).to(dev)
    for name,ch in (("attract",dict(q=-.001)),("gravity up",dict(g=-.005))):
        q,tg=H.clone(),est.clone()
        for a,v in ch.items(): i=NAMES.index(a); q[:,i]=v; tg[:,i]=v
        true=fly2(P[:,-1],V[:,-1],q,5)[0][:,1:]; w=m.where(m.roll(sync(z[:,-1],c,c+(tg-est)@A),c+(tg-est)@A,4)); s=P[:,-1,0]-P[:,-1,1]; u=(s/s.norm(dim=-1,keepdim=True))[:,None]
        f=(lambda x:-((x[:,:,0]-x[:,:,1])*u).sum(-1)) if "q" in ch else (lambda x:x[...,1].mean(2)); a,b=second(f(w).cpu()),second(f(true).cpu()); out[name]=dict(slope=((a*b).sum()/(b*b).sum()).item(),med=a.median().item(),med_true=b.median().item(),right_sign=(a.sign()==b.sign()).float().mean().item(),n=len(a),spread=(a-b).std().item(),corr=torch.corrcoef(torch.stack([a,b]))[0,1].item())
    return out
@torch.no_grad()
def pool():
    P,V,H=throws2(200000,TEST+5); s=(P[:,-1,0]-P[:,-1,1]).norm(dim=-1); ok=free(P[:,-1]).all(1)&(s>.15)&(s<.4)
    for i,v in ((2,-.001),(0,-.005)): q=H.clone(); q[:,i]=v; ok&=free(fly2(P[:,-1],V[:,-1],q,5)[0]).flatten(1).all(1)
    return P[ok][:500],V[ok][:500],H[ok][:500]
if __name__=="__main__":
    R=[]; POOL=pool()
    for x in sys.argv[2:]:
        lab,f=x.split("=",1); r=go(f); r["label"]=lab; R.append(r); print(f"\n{lab} s{r['seed']} R2 gravity {r['r2'][0]:.2f} drag {r['r2'][1]:.2f} charge {r['r2'][2]:.2f}")
        for k,v in r["tests"].items(): print(f"   {k:22s} error {v['err']:.3f} (untouched {v['off']:.3f})"+(f"  passing closer than 0.15: {v['err_near']:.3f} ({v['near']:.0%} of clips), others {v['err_far']:.3f}" if 'near' in v else ''))
        for k in ("attract","gravity up"): v=r[k]; print(f"   force test {k:11s} slope {v['slope']:.2f}, median {v['med']:+.4f} true {v['med_true']:+.4f}, right sign {v['right_sign']:.0%}, miss spread {v['spread']:.4f}, n={v['n']}",flush=True)
        json.dump(R,open(sys.argv[1],"w"),indent=1)

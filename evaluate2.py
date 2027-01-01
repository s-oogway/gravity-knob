"""Knob test. Labels are used here only, to name and calibrate the knob on in-range videos, and to score."""
import sys,json,torch; from world import *; from world2 import *
dev="mps"; G=[-.016,-.010,-.005,0.,.004,.007,.010,.013,.016,.022,.028]
def load(f):
    k=torch.load(f,map_location=dev); m=World(k["kind"],Eye(k["eye"]),k["K"]).to(dev); m.load_state_dict(k["state"]); return m.eval(),k
def lin(x,y):                                   # least squares with intercept
    X=torch.cat([x,torch.ones(len(x),1)],1); W=torch.linalg.lstsq(X,y).solution; return W
def r2(y,p): return 1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)
def accel(y,free):                              # fit y = a + b t + g t^2/2 on the first free-flight frames
    T=y.shape[1]; t=torch.arange(T).float(); X=torch.stack([torch.ones(T),t,t*t/2],1); return torch.linalg.lstsq(X.expand(len(y),T,3),y[...,None]).solution[:,2,0]
@torch.no_grad()
def codes(m,n,seed,rng=TRAIN):
    torch.manual_seed(seed); ph=sample_phys(n,dev,rng); pos,_=simulate(*sample_start(n,dev),ph,CTX+3); return torch.cat([m.infer(m.encode(render(q))) for q in pos.split(200)]),ph
@torch.no_grad()
def run(f):
    m,k=load(f); c,ph=codes(m,4000,10**6); ct,pt=codes(m,2000,10**6+1); c,ph,ct,pt=[x.cpu() for x in (c,ph,ct,pt)]
    res=dict(kind=k["kind"],eye=k["eye"],seed=k["seed"],r2=dict(zip("gde",r2(pt,torch.cat([ct,torch.ones(2000,1)],1)@lin(c,ph)).tolist())))
    cph=ph; sd=ph.std(0); A=lin((ph-ph.mean(0))/sd,c); knob=A[0]/sd[0]                # code change per unit g, drag and bounciness held fixed
    torch.manual_seed(7); rnd=torch.randn(len(knob)); rnd=rnd-(rnd@knob)/(knob@knob)*knob; rnd=rnd/rnd.norm()*knob.norm()
    # one shared set of new videos with in-range gravity; then imagine the future after turning the knob
    n=800; torch.manual_seed(10**6+2); ph=sample_phys(n,dev); T=CTX+3+ROLL; pos,_=simulate(*sample_start(n,dev),ph,CTX+3); z=m.encode(render(pos)); c0=m.infer(z); ghat=(torch.cat([c0.cpu(),torch.ones(n,1)],1)@lin(c,cph))[:,:1].to(dev); res["sweep"]=[]
    # exact state at last context frame, for the true continuation under the new gravity
    torch.manual_seed(10**6+2); ph=sample_phys(n,dev); p0,v0=sample_start(n,dev); pv=[p0,v0]
    full,_=simulate(p0,v0,ph,CTX+3); v=state_v(p0,v0,ph,CTX+3); p=full[:,-1]
    for g in G:
        q=ph.clone(); q[:,0]=g; true,hit=simulate(p,v,q,ROLL+1); true,hit=true[:,1:],hit[:,1:]; row=dict(g=g)
        for name,d,ref in (("knob",knob,ph[:,:1]),("read",knob,ghat),("random",rnd,ph[:,:1]),("off",knob*0,ph[:,:1])):   # "read": start from the model's own estimate of g, no label for the clip
            im=torch.cat([torch.sigmoid(m.decode(q)) for q in m.roll(z[:,-1],c0+(g-ref)*d.to(dev),ROLL).split(200)]); y=centre(im); err=(y-true).norm(dim=-1)
            row[name]=dict(err=err.mean().item(),err_end=err[:,-1].median().item(),mass=(im.sum((-1,-2))/render(true).sum((-1,-2))).mean().item())
            for L in (6,):
                lo=(true[...,1]>R+.03)&(true[...,1]<1-R-.03)&~hit; ok=lo[:,:L].all(1); a=accel(y[ok,:L,1].cpu(),None); b=accel(true[ok,:L,1].cpu(),None); row[name].update(acc=a.median().item(),acc_true=b.median().item(),n=int(ok.sum()))
        res["sweep"].append(row)
    ins=[r for r in res["sweep"] if .004<=r["g"]<=.016]; x=torch.tensor([r["g"] for r in ins]); y=torch.tensor([r["knob"]["acc"] for r in ins]); res["slope_in"]=lin(x[:,None],y)[0].item()
    return res,knob
def state_v(p,v,phys,T):
    g,d,e=(phys[:,i] for i in range(3)); h=1/SUB; p,v=p.clone(),v.clone()
    for _ in range((T-1)*SUB):
        v=v*(1-d[:,None]*h); v=torch.stack([v[:,0],v[:,1]+g*h],1); p=p+v*h; lo,hi=p<R,p>1-R; b=lo|hi; p=torch.where(lo,2*R-p,torch.where(hi,2*(1-R)-p,p)); v=torch.where(b,-v*e[:,None],v)
    return v
if __name__=="__main__":
    out=[]
    for f in sys.argv[1:]:
        r,_=run(f); out.append(r); print(f"\n{r['kind']} seed {r['seed']}  R2 g/drag/bounce "+" ".join(f"{v:.3f}" for v in r["r2"].values())+f"  in-range slope {r['slope_in']:.2f}")
        print("   g set |  imagined accel   true | pos err knob  random   off | ball size | no-label: accel  err")
        for s in r["sweep"]: print(f" {s['g']:+.3f} {'  ' if .004<=s['g']<=.016 else '* '}|  {s['knob']['acc']:+.4f}  {s['knob']['acc_true']:+.4f} |  {s['knob']['err']:.3f}  {s['random']['err']:.3f}  {s['off']['err']:.3f} | {s['knob']['mass']:.2f}  n={s['knob']['n']} | {s['read']['acc']:+.4f} {s['read']['err']:.3f}")
    json.dump(out,open("runs/eval.json","w"),indent=1)

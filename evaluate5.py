"""The fuller test the second audit asked for. python evaluate5.py out.json label=model.pt ...
The knobs start from the model's own reading of each clip, never from the true value."""
from evaluate4 import *; HALF=float(os.environ.get("HALF",.5))
TESTS=[("upside down",-.005,None),("speeding air",None,-.02),("thick air",None,.08),("honey",None,.12),("both: up + thick",-.005,.08),("both: up + speeding",-.005,-.02),("both: heavy + honey",.009,.12),("ordinary",.003,.02)]
@torch.no_grad()
def cache():                                     # fixed test clips, shared by every model
    pos,vs,ph=throws(1000,10**6+1); P,V,H=throws(30000,10**6+5); q=H.clone(); q[:,0]=-.005; t=fly(P[:,-1],V[:,-1],q,L+1)[0]; ok=free(t).all(1); return (pos,vs,ph),(P[ok][:500],V[ok][:500],H[ok][:500])
@torch.no_grad()
def go(f,data):
    m,k=load(f); _,_,pa,_,ca=watch(m,4000,10**6); ca,pa=ca.cpu(),pa.cpu(); sd=pa.std(0); A=(lin((pa-pa.mean(0))/sd,ca)[:2]/sd[:,None]).to(dev); read=lin(ca,pa); out=dict(kind=k["kind"],seed=k["seed"])
    def sync(z,c,c2): e=m.step(z,c2)-m.step(z,c); return torch.cat([z[:,:2],z[:,2:]-HALF*e[:,2:]],1)      # speed is read from the last two frames, so it lags half a frame when a knob turns
    def turn(pos,g,d,n):
        z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); c=m.infer(z); est=(one(c.cpu())@read).to(dev); tg=est.clone()
        if g is not None: tg[:,0]=g
        if d is not None: tg[:,1]=d
        return torch.cat([torch.nan_to_num(centre(torch.nan_to_num(torch.sigmoid(m.decode(a)))),nan=.5) for a in m.roll(sync(z[:,-1],c,c+(tg-est)@A),c+(tg-est)@A,n).split(100)]),torch.cat([torch.nan_to_num(centre(torch.nan_to_num(torch.sigmoid(m.decode(a)))),nan=.5) for a in m.roll(z[:,-1],c,n).split(100)])
    (pos,vs,ph),(P,V,H)=data; out["tests"]={}
    for name,g,d in TESTS:
        q=ph.clone()
        if g is not None: q[:,0]=g
        if d is not None: q[:,1]=d
        true=fly(pos[:,-1],vs[:,-1],q,21)[0][:,1:]; y,o=turn(pos,g,d,20); out["tests"][name]=[(y-true).norm(dim=-1).mean().item(),(o-true).norm(dim=-1).mean().item()]
    q=H.clone(); q[:,0]=-.005; true=fly(P[:,-1],V[:,-1],q,L+1)[0][:,1:]; y,_=turn(P,-.005,None,L); a,b=accel(y[...,1].cpu()),accel(true[...,1].cpu()); torch.manual_seed(0); i=torch.randint(0,len(a),(2000,len(a))); r=a[i].median(1).values/b[i].median(1).values
    out.update(n=len(a),pull=(a.median()/b.median()).item(),ci=[r.quantile(.025).item(),r.quantile(.975).item()],miss=(a-b).abs().mean().item()); return out
if __name__=="__main__":
    data=cache(); R=[]
    for x in sys.argv[2:]:
        lab,f=x.split("=",1); r=go(f,data); r["label"]=lab; R.append(r); print(f"{lab:16s} s{r['seed']} pull {r['pull']:.2f} [{r['ci'][0]:.2f},{r['ci'][1]:.2f}] n={r['n']} | "+"  ".join(f"{k} {v[0]:.3f}" for k,v in r["tests"].items()),flush=True); json.dump(R,open(sys.argv[1],"w"),indent=1)

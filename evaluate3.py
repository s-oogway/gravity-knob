"""Knob test, open air. python evaluate3.py out.json runs3/*.pt   Labels only name/calibrate the knob on in-range clips, and score."""
import json; from openair import *
G=[-.005,-.003,-.001,0.,.001,.003,.005,.007,.009]; N=16; L=8
def load(f):
    k=torch.load(f,map_location=dev); m=World(k["kind"],Eye("places"),k["K"]).to(dev); m.load_state_dict(k["state"]); return m.eval(),k
def one(x): return torch.cat([x,torch.ones(len(x),1)],1)
def lin(x,y): return torch.linalg.lstsq(one(x),y,driver="gelsd").solution
def accel(y): t=torch.arange(y.shape[1]).float(); X=torch.stack([torch.ones_like(t),t,t*t/2],1); return torch.linalg.lstsq(X.expand(len(y),-1,3),y[...,None]).solution[:,2,0]
@torch.no_grad()
def watch(m,n,seed):
    pos,vs,ph=throws(n,seed); z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); return pos,vs,ph,z,m.infer(z)
@torch.no_grad()
def knob_of(m):
    _,_,ph,_,c=watch(m,4000,10**6); c,ph=c.cpu(),ph.cpu(); sd=ph.std(0); A=lin((ph-ph.mean(0))/sd,c); return A[0]/sd[0],lin(c,ph)
@torch.no_grad()
def run(f):
    m,k=load(f); knob,read=knob_of(m); pos,vs,ph,z,c=watch(m,2000,10**6+1); y=ph.cpu(); p=one(c.cpu())@read; r2=(1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)).tolist(); gh=p[:,:1].to(dev)
    torch.manual_seed(7); rnd=torch.randn(len(knob)); rnd=rnd-(rnd@knob)/(knob@knob)*knob; rnd=rnd/rnd.norm()*knob.norm(); rows=[]
    for g in G:
        q=ph.clone(); q[:,0]=g; true=fly(pos[:,-1],vs[:,-1],q,N+1)[0][:,1:]; vis=inside(true).cumprod(1).bool(); r=dict(g=g,clips=int(vis[:,:L].all(1).sum()))
        for name,d,ref in (("knob",knob,gh),("labelled",knob,ph[:,:1]),("random",rnd,gh),("off",knob*0,gh)):
            im=torch.cat([torch.sigmoid(m.decode(a)) for a in m.roll(z[:,-1],c+(g-ref)*d.to(dev),N).split(200)]); im=torch.nan_to_num(im); yy=centre(im); e=(yy-true).norm(dim=-1); ok=vis[:,:L].all(1); a=accel(yy[ok,:L,1].cpu()); b=accel(true[ok,:L,1].cpu())
            size=(im.sum((-1,-2))/render(true).sum((-1,-2)))[vis].mean().item(); r[name]=dict(err=e[vis].mean().item(),err8=e[ok,:L].mean().item(),miss=(a-b).abs().mean().item(),frames=vis.sum(1).float().mean().item(),acc=a.median().item(),q=a.quantile(torch.tensor([.1,.9])).tolist(),true=b.median().item(),size=size)
        rows.append(r)
    ins=[r for r in rows if .001<=r["g"]<=.005]; s=lin(torch.tensor([[r["g"]] for r in ins]),torch.tensor([[r["knob"]["acc"]] for r in ins]))[0].item()
    return dict(kind=k["kind"],seed=k["seed"],r2_g=r2[0],r2_drag=r2[1],slope_in=s,rows=rows)
if __name__=="__main__":
    out=[]
    for f in sys.argv[2:]:
        r=run(f); out.append(r); print(f"\n{r['kind']} seed {r['seed']}  R2 g {r['r2_g']:.3f} drag {r['r2_drag']:.3f}  in-range slope {r['slope_in']:.2f}\n   g set | imagined   (10-90%)          true   | err knob random  off  labelled | size | clips")
        for s in r["rows"]: a=s["knob"]; print(f" {s['g']:+.3f}{' ' if .001<=s['g']<=.005 else '*'} | {a['acc']:+.4f} ({a['q'][0]:+.4f},{a['q'][1]:+.4f}) {a['true']:+.4f} | {a['err']:.3f}  {s['random']['err']:.3f}  {s['off']['err']:.3f}  {s['labelled']['err']:.3f} | {a['size']:.2f} | {s['clips']}")
        json.dump(out,open(sys.argv[1],"w"),indent=1)

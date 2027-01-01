"""Knob test in the soft box. python evaluate4.py out.json runs4/*.pt"""
import json; from softbox import *; from evaluate3 import load,one,lin,accel
G=[-.005,-.003,-.001,0.,.001,.003,.005,.007,.009]; N=40; L=6
@torch.no_grad()
def watch(m,n,seed):
    pos,vs,ph=throws(n,seed); z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); return pos,vs,ph,z,m.infer(z)
@torch.no_grad()
def knob_of(m):
    _,_,ph,_,c=watch(m,4000,10**6); c,ph=c.cpu(),ph.cpu(); sd=ph.std(0); A=lin((ph-ph.mean(0))/sd,c); return A[0]/sd[0],lin(c,ph)
@torch.no_grad()
def run(f,n=1000):
    m,k=load(f); knob,read=knob_of(m); pos,vs,ph,z,c=watch(m,n,10**6+1); y=ph.cpu(); p=one(c.cpu())@read; r2=(1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)).tolist(); gh=p[:,:1].to(dev); rows=[]
    torch.manual_seed(7); rnd=torch.randn(len(knob)); rnd=rnd-(rnd@knob)/(knob@knob)*knob; rnd=rnd/rnd.norm()*knob.norm()
    for g in G:
        q=ph.clone(); q[:,0]=g; true=fly(pos[:,-1],vs[:,-1],q,N+1)[0][:,1:]; ok=free(true[:,:L]).all(1)&free(pos[:,-1]); r=dict(g=g,clips=int(ok.sum()))
        for name,d in (("knob",knob),("random",rnd),("off",knob*0)):
            yy=torch.cat([torch.nan_to_num(centre(torch.nan_to_num(torch.sigmoid(m.decode(a)))),nan=.5) for a in m.roll(z[:,-1],c+(g-gh)*d.to(dev),N).split(100)]); e=(yy-true).norm(dim=-1); a=accel(yy[ok,:L,1].cpu()); b=accel(true[ok,:L,1].cpu())
            r[name]=dict(acc=a.median().item(),true=b.median().item(),miss=(a-b).abs().mean().item(),e10=e[:,:10].mean().item(),e20=e[:,:20].mean().item(),e40=e.mean().item(),h=yy[:,20:,1].mean().item(),htrue=true[:,20:,1].mean().item())
        rows.append(r)
    return dict(kind=k["kind"],seed=k["seed"],r2_g=r2[0],r2_drag=r2[1],rows=rows)
def show(r):
    print(f"\n{r['kind']} seed {r['seed']}  R2 g {r['r2_g']:.3f} drag {r['r2_drag']:.3f}\n   g set | pull imagined true    miss   | e10    e20    e40   (off e20) | late height imagined true | clips")
    for s in r["rows"]: a=s["knob"]; print(f" {s['g']:+.3f}{' ' if .001<=s['g']<=.005 else '*'} | {a['acc']:+.4f} {a['true']:+.4f} {a['miss']:.4f} | {a['e10']:.3f}  {a['e20']:.3f}  {a['e40']:.3f}  ({s['off']['e20']:.3f}) | {1-a['h']:.2f} {1-a['htrue']:.2f} | {s['clips']}",flush=True)
if __name__=="__main__":
    out=[]
    for f in sys.argv[2:]: r=run(f); out.append(r); show(r); json.dump(out,open(sys.argv[1],"w"),indent=1)

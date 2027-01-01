"""Turn the drag knob. python drag4.py out.json models..."""
from evaluate4 import *
Ds=[-.02,0.,.02,.04,.06,.08,.12]
@torch.no_grad()
def go(f,n=1000):
    m,k=load(f); _,_,pa,_,ca=watch(m,4000,10**6); ca,pa=ca.cpu(),pa.cpu(); sd=pa.std(0); A=lin((pa-pa.mean(0))/sd,ca); kd=(A[1]/sd[1]).to(dev); read=lin(ca,pa); pos,vs,ph,z,c=watch(m,n,10**6+1); dh=(one(c.cpu())@read)[:,1:2].to(dev); rows=[]
    for d in Ds:
        q=ph.clone(); q[:,1]=d; true,tv=fly(pos[:,-1],vs[:,-1],q,N+1); true=true[:,1:]; ok=free(true[:,:L]).all(1)&free(pos[:,-1]); r=dict(d=d)
        for name,s in (("knob",1.),("off",0.)):
            yy=torch.cat([torch.nan_to_num(centre(torch.nan_to_num(torch.sigmoid(m.decode(a)))),nan=.5) for a in m.roll(z[:,-1],c+s*(d-dh)*kd,N).split(100)]); e=(yy-true).norm(dim=-1); sp=lambda y:(y[:,11:21]-y[:,10:20]).norm(dim=-1).mean().item()
            r[name]=dict(e20=e[:,:20].mean().item(),e40=e.mean().item(),speed=sp(yy),speed_true=sp(true),acc=accel(yy[ok,:L,1].cpu()).median().item(),true=accel(true[ok,:L,1].cpu()).median().item())
        rows.append(r)
    return dict(kind=k["kind"],seed=k["seed"],rows=rows)
if __name__=="__main__":
    out=[]
    for f in sys.argv[2:]:
        r=go(f); out.append(r); print(f"\n{r['kind']} seed {r['seed']}\n  drag set | e20 knob  off  | speed at frames 11-20: knob  off  true | pull knob true")
        for s in r["rows"]: a,b=s["knob"],s["off"]; print(f"  {s['d']:+.2f}{' ' if 0<=s['d']<=.04 else '*'}  | {a['e20']:.3f}  {b['e20']:.3f} | {a['speed']:.4f} {b['speed']:.4f} {a['speed_true']:.4f} | {a['acc']:+.4f} {a['true']:+.4f}",flush=True)
        json.dump(out,open(sys.argv[1],"w"),indent=1)

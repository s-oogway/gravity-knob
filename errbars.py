"""Does the model know when it's unsure? A 90% range for every reading.  python errbars.py read seed-of-clips model.pt ...   then   python errbars.py score out.json name ...
read: saves, clip by clip, the miss of the whole-clip reader, its plain spread (noise only) and how much it would move if the learned physics gave a small random kick each frame.
score: the allowance and the stretch are set on clips inside the training range only, then every world is scored."""
from limit import *
WHERE=(("inside the range",{}),("charge -0.001",dict(q=-.001)),("charge -0.0005",dict(q=-.0005)),("gravity -0.005",dict(g=-.005)),("both",dict(q=-.001,g=-.005))); CHANGED={"charge -0.001":[2],"charge -0.0005":[2],"gravity -0.005":[0],"both":[0,2],"inside the range":[0,1,2]}; MID=torch.tensor([(a+b)/2 for a,b in RANGE.values()]); SPREAD=torch.tensor([(b-a)/12**.5 for a,b in RANGE.values()])
_t=torch.arange(T).double()[:,None]-torch.arange(T).double()[None]; KICK=torch.einsum("tk,sk->ts",_t.clamp_min(0),_t.clamp_min(0))       # a kick in frame k moves the ball (t-k) times as far by frame t
def spreads(new,im,y,noise,R0):                      # -> forces read, plain spread, spread caused by kicks of size 1 in every frame
    c=new(im,y,noise); x=new.x; _,J=new.slopes(x); W=(new.W/max(noise,.02)**2).cpu().double(); J=J.cpu().double(); WJ=torch.einsum("btij,btjk->btik",W,J); pr=torch.ones(x.shape[1]).double(); pr[:8]=1e-6
    C=torch.linalg.inv(torch.einsum("btik,btil->bkl",J,WJ)+torch.diag(pr)); A=torch.zeros(x.shape[1],3).double(); A[8:]=new.L.cpu().double().T@R0[:-1,:3].double()       # code -> forces
    G=torch.einsum("btik,bkl,lf->btif",WJ,C,A); return (one(c.cpu())@R0)[:,:3],torch.einsum("lf,blm,mf->bf",A,C,A).sqrt(),torch.einsum("btif,ts,bsif->bf",G,KICK,G).sqrt()
@torch.no_grad()
def read(f,seed,n):
    m,_=load_any(f); m.align=False; cal=worlds(4000,seed+77); c0=old(m,spots(m,film_(cal))[0]); new=New(m,c0); R0=lin(c0.cpu(),cal[:,8:]); D={}; t=time.time()
    for k,(name,ch,s,k_n) in enumerate([("allowance",{},0.,n)]+[("stretch",{},s,n) for s in (.05,.1,.2)]+[(a,b,s,n) for s in (.05,.1,.2,.4) for a,b in WHERE]):
        th=worlds(k_n,seed+100+k,**ch); im=noisy(th,s,seed+200+k); y,_=spots(m,im,True); e,p,q=spreads(new,im,y,s,R0); D[name,s]=dict(read=e,miss=e-th[:,8:],plain=p.float(),kick=q.float(),cost=new.cost.cpu()); print(f"{f} {name} {s} {time.time()-t:.0f}s",flush=True)
    torch.save(D,f"{os.path.dirname(f)}/bars_{os.path.basename(f)[:-3]}.pt")
def score(D,how="kickfar"):
    """allowance: one number per force, from clips without noise. stretch: one number per force, so that 90% of other inside clips are covered."""
    far=lambda d:(1+((d["read"]-MID)/SPREAD).pow(2).sum(1,keepdim=True)).sqrt()       # as in any fitted straight line, what was learned is less certain the further the forces lie from those it learned on. Uses the reading, never the truth
    u=lambda d:(d["kick"] if "kick" in how else torch.ones_like(d["kick"]) if "flat" in how else 0*d["kick"])*(far(d) if "far" in how else 1); a=D["allowance",0.]; r=(a["miss"].abs()/u(a).clamp_min(1e-30)).kthvalue(int(.683*len(a["miss"])),0)[0] if how!="none" else torch.zeros(3)
    sd=lambda d:(d["plain"]**2+(r*u(d))**2).sqrt(); z=torch.cat([D["stretch",s]["miss"].abs()/sd(D["stretch",s]) for s in (.05,.1,.2)]); q=z.kthvalue(int(.9*(len(z)+1)),0)[0]; out=[]
    for (name,s),d in D.items():
        if name in("allowance","stretch"): continue
        half=q*sd(d); miss=d["miss"].abs(); w=half[:,2]; lo,hi=(w<=w.kthvalue(len(w)//5)[0]),(w>=w.kthvalue(len(w)-len(w)//5)[0]); out.append(dict(world=name,noise=s,plain=(miss<=1.645*d["plain"]).float().mean(0).tolist(),cover=(miss<=half).float().mean(0).tolist(),half=half.median(0)[0].tolist(),half_rms=(half**2).mean(0).sqrt().tolist(),tells=(miss[hi,2].median()/miss[lo,2].median()).item()))
    return out,r.tolist(),q.tolist()
def show(name,D,how):
    out,r,q=score(D,how); print(f"\n{name} [{how}] allowance {' '.join(f'{x:.2e}' for x in r)} stretch {' '.join(f'{x:.2f}' for x in q)}   columns: gravity drag charge, * = the force that was changed")
    for k in out: f=lambda v:" ".join(f"{100*x:4.0f}%{'*' if i in CHANGED[k['world']] else ' '}" for i,x in enumerate(v)); print(f"  noise {k['noise']:<4} {k['world']:17s} plain covers {f(k['plain'])} | corrected covers {f(k['cover'])} | half width {' '.join(f'{x:.1e}' for x in k['half'])} | widest/narrowest fifth, charge error {k['tells']:.1f}")
    return out
if __name__=="__main__":
    import json
    if sys.argv[1]=="read": [read(f,int(sys.argv[2]),int(os.environ.get("N",600))) for f in sys.argv[3:]]
    else: R={f:show(f,torch.load(f"runs6/bars_{f}.pt"),os.environ.get("HOW","kickfar")) for f in sys.argv[3:]}; json.dump(R,open(sys.argv[2],"w"),indent=1)

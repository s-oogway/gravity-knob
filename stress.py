"""Try to break it: heavy noise, missing frames, and worlds that don't follow the rule it learned.
python stress.py read clipseed clips model.pt ...   saves runs8/stress_<model>.pt      python stress.py score out.json seed ...      DEV=cpu python stress.py ceiling clipseed clips
Ranges are errbars.py's, unchanged. The alarm is new: how badly the best imagined path still misses the clip. Its limit is set on clips inside the training range only."""
from errbars import *; import bound as Bd
OUT=os.environ.get("STRESS","runs8"); AT0=dict(q=-.001); NOISES=(.1,.2,.3,.4,.6); GAPS=(3,6,9,12); POWERS=(1.,1.5,2.5,3.,4.); WINDS=(.0001,.0003,.001,.003)
# name, forces that are fixed, noise, frames missing, power of distance in the force rule (2 is the one it learned), sideways wind (it has never seen any)
CONDS=[("allowance",{},0.,0,2.,0.)]+[("stretch",{},s,0,2.,0.) for s in (.05,.1,.2)]+[("alarm",{},.1,0,2.,0.)]
CONDS+=[(a,b,s,0,2.,0.) for s in NOISES for a,b in (("inside",{}),("attract",AT0))]+[("gravity up",dict(g=-.005),.1,0,2.,0.)]
CONDS+=[(a,b,.1,k,2.,0.) for k in GAPS for a,b in (("inside",{}),("attract",AT0))]+[("power",{},.1,0,p,0.) for p in POWERS]+[("wind",{},.1,0,2.,w) for w in WINDS]
def flyx(th,power=2.,wind=0.,n=T):                   # twoballs.fly2 with another power of distance and a sideways wind. The force at distance 0.4 is the same for every power
    p,v,ph=th[:,:4].view(-1,2,2),th[:,4:8].view(-1,2,2),th[:,8:]; h=1/SUB; out=[p]; lo,hi=R+CUSH,1-R-CUSH; g,d,q=(ph[:,i,None,None] for i in range(3)); down=torch.tensor([0.,1.],device=p.device); side=torch.tensor([1.,0.],device=p.device); k=(.4**2+SOFT**2)**((power+1)/2-1.5)
    for _ in range(n-1):
        for _ in range(SUB):
            s=p[:,:1]-p[:,1:]; f=q*k*s/((s**2).sum(-1,keepdim=True)+SOFT**2)**((power+1)/2); a=SPRING*((lo-p).clamp_min(0)-(p-hi).clamp_min(0))+g*down+wind*side+torch.cat([f,-f],1); v=v*(1-d*h)+a*h; p=p+v*h
        out.append(p)
    return torch.stack(out,1)
def gaps(n,k,seed):                                  # -> which frames are seen, k of T missing at random in every clip
    torch.manual_seed(seed); return torch.rand(n,T).argsort(1).argsort(1)>=k
def follow_gaps(y,t):                                # twins.follow for frames at uneven times t: smallest total change of speed
    N,K=y.shape[:2]; Y=torch.stack([y,y.flip(2)],2); best=torch.zeros(N,2,2,device=y.device); best[:,1]=1e9; back=[]; dt=(t[:,1:]-t[:,:-1]).float()[:,:,None,None,None,None,None]
    for i in range(2,K):
        c=((Y[:,i,None,None,:]-Y[:,i-1,None,:,None])/dt[:,i-1]-(Y[:,i-1,None,:,None]-Y[:,i-2,:,None,None])/dt[:,i-2]).pow(2).sum((-1,-2)); tot=best[...,None]+c; best,j=tot.min(1); back.append(j)
    k=best.flatten(1).argmin(1); a,b=k//2,k%2; o=[b,a]; j=torch.arange(N,device=y.device)
    for i in reversed(back): o.append(i[j,o[-1],o[-2]])
    o=torch.stack(o[::-1],1); return torch.gather(Y,2,o[:,:,None,None,None].expand(-1,-1,1,2,2))[:,:,0]
def fill(y,t):                                       # places at the seen times -> all T frames, straight lines between (and beyond) them
    g=torch.arange(T,device=y.device).expand(len(y),T).contiguous(); i=torch.searchsorted(t.contiguous(),g).clamp(1,t.shape[1]-1); take=lambda i: torch.gather(y,1,i[:,:,None,None].expand(-1,-1,2,2)); a,b=take(i-1),take(i); ta,tb=t.gather(1,i-1),t.gather(1,i); return a+(b-a)*((g-ta)/(tb-ta)).clamp(-1,2)[:,:,None,None]
class Gappy(New):                                    # limit.New told which frames are missing: they weigh nothing, and are filled in by the path
    seen=None
    def __call__(s,im,y,noise,iters=20):
        seen=s.seen if s.seen is not None else torch.ones(y.shape[:2]).bool()      # none missing: same answer as limit.New, checked
        im=im.flatten(0,1); pic=s.m.one.pic; shape=y.shape; S=seen.to(dev).float()[:,:,None,None]
        for turn in range(3):
            W=sharp_(pic,y)*S; a=[s.search(y,W,noise,iters,c,rough=turn<2,grow=g) for c in (None,old(s.m,y)) for g in (False,True)]+([s.search(y,W,noise,iters,None,rough=turn<2,x0=x)] if turn else [])
            k=torch.stack([q[1] for q in a]).argmin(0); x=torch.stack([q[0] for q in a])[k,torch.arange(len(y),device=dev)]; s.cost=torch.stack([q[1] for q in a]).min(0)[0]; s.x,s.W,s.miss=x,W,s.path(x)-y.flatten(2)
            if turn==2: break
            P=s.path(x).view(shape).clamp(-2.5,2.5); p=P.flatten(0,1); v=y.flatten(0,1); f=v.flip(1); v=torch.where(((f-p).pow(2).sum((1,2))<(v-p).pow(2).sum((1,2)))[:,None,None],f,v)
            u,cu=zip(*[refine(pic,q,a_) for q,a_ in zip(im.split(8192),p.split(8192))]); u,cu=torch.cat(u),torch.cat(cu); cv=torch.cat([(torch.sigmoid(drawn(pic,b))-q.flatten(1)).pow(2).sum(1) for q,b in zip(im.split(8192),v.split(8192))]); y=torch.where((cu<cv+max(noise,.02)**2)[:,None,None],u,v).view(shape); y=torch.where(S>0,y,P)
        return s.mu+x[:,8:]@s.L.T
@torch.no_grad()
def one_cond(m,new,R0,i,c,n,seed):
    name,ch,s,k,power,wind=c; th=worlds(n,seed+100+i,**ch); im=both(flyx(th.to(dev),power,wind)); torch.manual_seed(seed+200+i); im=im+s*torch.randn_like(im); seen=None
    if k:
        seen=gaps(n,k,seed+300+i); t=seen.nonzero()[:,1].view(n,T-k).to(dev); im=torch.where(seen.to(dev)[:,:,None,None],im,torch.zeros_like(im)); im_=torch.gather(im,1,t[:,:,None,None].expand(-1,-1,32,32)); y,_=spots(m,im_,True); y=fill(follow_gaps(y,t),t)
    else: y,_=spots(m,im,True)
    new.seen=seen; e,p,q=spreads(new,im,y,s,R0); return dict(read=e,miss=e-th[:,8:],plain=p.float(),kick=q.float(),cost=new.cost.cpu(),path_miss=new.miss.cpu(),weight=(new.W/s**2).cpu() if s else None)
def read8(f,seed,n):
    m,_=load_any(f); m.align=False; cal=worlds(4000,seed+77); c0=old(m,spots(m,film_(cal))[0]); new=Gappy(m,c0); R0=lin(c0.cpu(),cal[:,8:]); os.makedirs(OUT,exist_ok=True); p=f"{OUT}/stress_{os.path.basename(f)[:-3]}.pt"; D=torch.load(p) if os.path.exists(p) else {}; META=("meta",); assert not D or D.get(META,(seed,n))==(seed,n),f"{p} holds other clips"; D[META]=(seed,n); t=time.time()
    for i,c in enumerate(CONDS):
        key=(c[0],*c[2:])
        if key in D or os.environ.get("ALARM") and (c[0] not in("alarm","attract","gravity up","power","wind") or c[2]!=.1 or c[3]): continue
        D[key]=one_cond(m,new,R0,i,c,2*n if c[0]=="alarm" else n,seed); torch.save(D,p); print(f"{f} {key} {time.time()-t:.0f}s",flush=True)
def ceiling(seed,n,s=.1):                            # the best possible watcher that is allowed 1 false alarm in 100 at EVERY setting of the forces, told the true rules and exactly what might be wrong. (An alarm held to 1 in 100 only on average could beat it by a few points.) Also saves, clip by clip, the forces that the learned rule, done perfectly, fits best
    from scipy.stats import norm; import numpy as np; r={}; BEST={}
    for i,(name,ch,_,k,power,wind) in enumerate(CONDS):
        if name not in("power","wind"): continue
        L=[]; E=[]
        for t in worlds(n,seed+100+i).double().split(50):
            x=both(flyx(t,power,wind)).flatten(1); q=t.clone(); lam=torch.full((len(q),),1e-4).double(); y,J,H=Bd.info(Bd.film,q); cost=((x-y)**2).sum(1)
            for _ in range(15):
                g=J.transpose(1,2)@(x-y)[...,None]; D=torch.diag_embed(H.diagonal(dim1=1,dim2=2)); st=torch.linalg.solve(H+lam[:,None,None]*D,g)[...,0]*Bd.SCALE; z=q+st; yn,Jn,Hn=Bd.info(Bd.film,z); c=torch.nan_to_num(((x-yn)**2).sum(1),nan=1e30); ok=c<cost
                q=torch.where(ok[:,None],z,q); y=torch.where(ok[:,None],yn,y); J=torch.where(ok[:,None,None],Jn,J); H=torch.where(ok[:,None,None],Hn,H); cost=torch.where(ok,c,cost); lam=torch.where(ok,lam*.1,lam*10)
            L.append(cost); E.append(q[:,8:]-t[:,8:])
        L=torch.cat(L).numpy(); e=torch.cat(E); BEST[name,s,0,power,wind]=e.float(); os.makedirs(OUT,exist_ok=True); torch.save(BEST,f"{OUT}/bestfit_{seed}_{n}.pt"); r[f"{name} {power if name=='power' else wind}"]=dict(caught=float(norm.cdf(np.sqrt(L)/s-2.326).mean()),shift=e.median(0)[0].tolist()); print(name,power,wind,f"best possible watcher catches {r[f'{name} {power if name=='power' else wind}']['caught']:.1%}; true-rule fit moves forces by (median) {' '.join(f'{v:+.1e}' for v in e.median(0)[0].tolist())}",flush=True)
    return r
def score8(D,BEST):                                  # ranges as in errbars.score; alarm limit from ordinary clips. BEST: what a perfect reader that believes the learned rule would read, minus the matched forces
    far=lambda d:(1+((d["read"]-MID)/SPREAD).pow(2).sum(1,keepdim=True)).sqrt(); u=lambda d:d["kick"]*far(d); get=lambda n: [d for k,d in D.items() if k[0]==n]; a=get("allowance")[0]
    r=(a["miss"].abs()/u(a).clamp_min(1e-30)).kthvalue(int(.683*len(a["miss"])),0)[0]; sd=lambda d:(d["plain"]**2+(r*u(d))**2).sqrt(); z=torch.cat([d["miss"].abs()/sd(d) for d in get("stretch")]); q=z.kthvalue(int(.9*(len(z)+1)),0)[0]; c=get("alarm")[0]["cost"]; lim=c.quantile(.99); torch.manual_seed(0); lims=c[torch.randint(0,len(c),(1000,len(c)))].quantile(.99,1).quantile(torch.tensor([.05,.95])).tolist(); out={}
    for k in CONDS:
        key=(k[0],*k[2:])
        if k[0] in("allowance","stretch","alarm") or key not in D: continue
        d=D[key]; half=q*sd(d); ok=d["miss"].abs()<=half; ring=d["cost"]>lim; true=d["read"]-d["miss"]; full=key[1]==.1 and not key[2]; e=dict(world=key[0],noise=key[1],gone=key[2],power=key[3],wind=key[4],n=len(ok),cover=ok.float().mean(0).tolist(),sign=(d["read"].sign()==true.sign()).float().mean(0).tolist(),half=half.median(0)[0].tolist(),miss=d["miss"].abs().median(0)[0].tolist(),bias=d["miss"].median(0)[0].tolist())
        if full: e.update(rings=ring.float().mean().item(),quiet=int((~ring).sum()),quiet_ok=ok[~ring].sum(0).tolist())      # the limit was set on full clips at noise 0.1, so it means nothing elsewhere
        if BEST and key in BEST: w=BEST[key]; assert len(w)==len(ok); e.update(best_cover=((d["miss"]-w).abs()<=half).float().mean(0).tolist(),perfect_cover=(w.abs()<=half).float().mean(0).tolist())
        out[" ".join(map(str,key))]=e
    out["_limit"]=dict(limit=lim.item(),resampled=lims); return out
def verdicts(R):                                     # K1 to K6, by the stricter reading (notes/Predictions-breaking.md)
    S=list(R); g=lambda s,w,noise=.1,gone=0,p=2.,wind=0.: R[s][f"{w} {noise} {gone} {p} {wind}"]; mean=lambda v:sum(v)/len(v); V={}
    works=lambda s,noise,gone: g(s,"inside",noise,gone)["cover"][2]>=.8 and g(s,"attract",noise,gone)["cover"][2]>=.8 and g(s,"attract",noise,gone)["sign"][2]>=.95
    def say(k,ok,t): V[k]=dict(met=bool(ok),text=t); print(f"{k} {'MET' if ok else 'FAILED'}: {t}")
    f=[(s,x) for s in S for x in (.1,.2) if not works(s,x,0)]; say("K1",not f,f"works at noise 0.1 and 0.2 on every model; fails for (model, noise): {f or 'none'}")
    f=[s for s in S if not works(s,.1,6)]; say("K2",not f,f"works with 6 of 18 frames missing on every model; fails for: {f or 'none'}")
    f=[(s,x,k,round(g(s,"inside",x,k)["cover"][2],3)) for s in S for x,k in [(x,0) for x in NOISES]+[(.1,k) for k in GAPS] if g(s,"inside",x,k)["cover"][2]<.8]; say("K3",not f,f"charge ranges cover at least 80% inside the range at every noise and gap level; under it, as (model, noise, missing, cover): {f or 'none'}")
    a={w:mean([g(s,w)["rings"] for s in S]) for w in ("attract","gravity up")}; say("K4",all(x<=.05 for x in a.values()),f"alarm stays quiet when only the forces are new, 5% at most: {' '.join(f'{k} {v:.1%}' for k,v in a.items())}")
    a={"power 1":(mean([g(s,"power",p=1.)["rings"] for s in S]),.5),"power 3":(mean([g(s,"power",p=3.)["rings"] for s in S]),.5),"wind 0.001":(mean([g(s,"wind",wind=.001)["rings"] for s in S]),.9)}; say("K5",all(x>=y for x,y in a.values()),f"alarm notices wrong physics: {', '.join(f'{k} {x:.1%} (bar {y:.0%})' for k,(x,y) in a.items())}")
    T=[]; ok=True
    for p,w in [(p,0.) for p in POWERS]+[(2.,w) for w in WINDS]:
        e=[g(s,"wind" if w else "power",p=p,wind=w) for s in S]; e=[x for x in e if x["quiet"]]; n=sum(x["quiet"] for x in e); name=f"wind {w}" if w else f"power {p:g}"
        if not e: T.append(f"{name}: no quiet clips, not tested"); continue
        m=mean([x["quiet_ok"][2]/x["quiet"] for x in e]); ok&=m>=.8; T.append(f"{name}: {m:.0%} (pooled {sum(x['quiet_ok'][2] for x in e)/n:.0%}, {n} quiet clips, {len(e)} models)")
    say("K6",ok,"charge covered when the alarm was quiet, 80% at least in every world: "+"; ".join(T))
    for what,L,f in (("noise",NOISES,lambda s,x:works(s,x,0)),("missing frames",GAPS,lambda s,x:works(s,.1,x))): print(f"breaking point, {what}: "+", ".join(f"{s}: {next((x for x in L if not f(s,x)),'none up to '+str(L[-1]))}" for s in S)); V["breaks "+what]={s:next((x for x in L if not f(s,x)),None) for s in S}
    return V
if __name__=="__main__":
    import json
    if sys.argv[1]=="read": [read8(f,int(sys.argv[2]),int(sys.argv[3])) for f in sys.argv[4:]]
    if sys.argv[1]=="ceiling": json.dump(ceiling(int(sys.argv[2]),int(sys.argv[3])),open(os.environ.get("TO","results/stress_ceiling.json"),"w"),indent=1)
    if sys.argv[1]=="score":                         # python stress.py score out.json seed ...
        D={k:torch.load(f"{OUT}/stress_grow_{k}.pt") for k in sys.argv[3:]}; m={d[("meta",)] for d in D.values()}; assert len(m)==1,m; b="%s/bestfit_%d_%d.pt"%(OUT,*m.pop()); BEST=torch.load(b) if os.path.exists(b) else None; R={k:score8(d,BEST) for k,d in D.items()}; n=len(R)
        sh=lambda v:f"{100*sum(v)/len(v):4.0f}% ({100*min(v):.0f}-{100*max(v):.0f})"; row=lambda c:[R[k][c] for k in R]
        print(f"{n} models. Mean (lowest to highest model). One model's coverage is uncertain by about {100*(.09/next(v['n'] for c,v in R[next(iter(R))].items() if c!='_limit'))**.5:.1f} points from the choice of clips alone")
        for c in next(iter(R.values())):
            if c=="_limit": continue
            v=row(c); print(f"{c:26s} charge covered {sh([x['cover'][2] for x in v])} gravity {sh([x['cover'][0] for x in v])} drag {sh([x['cover'][1] for x in v])} | right sign {sh([x['sign'][2] for x in v])} | half width, charge {sum(x['half'][2] for x in v)/n:.1e}"+(f" | alarm rings {sh([x['rings'] for x in v])}" if "rings" in v[0] else "")+(f" | of the best-fitting charge {sh([x['best_cover'][2] for x in v])}, a perfect reader of the matched charge {sh([x['perfect_cover'][2] for x in v])}" if "best_cover" in v[0] else ""))
        print("alarm limits:"," ".join(f"{k}: {R[k]['_limit']['limit']:.0f} ({R[k]['_limit']['resampled'][0]:.0f} to {R[k]['_limit']['resampled'][1]:.0f})" for k in R)); V=verdicts(R) if all(len(R[k])==len(CONDS)-4 for k in R) else print("not every condition has run, so no verdicts"); json.dump(dict(verdicts=V,models=R),open(sys.argv[2],"w"),indent=1)

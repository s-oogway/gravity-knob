"""Read the forces off noisy video and compare the error with the best possible. python limit.py clipseed clips out.json model.pt ...
old = code solved from frame-to-frame changes. new = the imagined path that best fits the whole clip. Neither uses labels; both share one kind of straight-line readout."""
import sys; from evaluate6 import *; from twins import *
def worlds(n,seed,**ch):
    torch.manual_seed(seed); ph=torch.stack([torch.rand(n)*(b-a)+a for a,b in RANGE.values()],1); p=torch.rand(n,4)*(1-2*R)+R; v=(torch.rand(n,4)*2-1)*.06
    for a,x in ch.items(): ph[:,NAMES.index(a)]=x
    return torch.cat([p,v,ph],1)                     # same draw as bound.clips
def film_(th): th=th.to(dev); return both(fly2(th[:,:4].view(-1,2,2),th[:,4:8].view(-1,2,2),th[:,8:],T)[0])
def noisy(th,s,seed): x=film_(th); torch.manual_seed(seed); return x+s*torch.randn_like(x)
@torch.no_grad()
def spots(m,im,repair=False):                        # noisy film -> places in the model's own units, followed through time. repair: a frame whose leftover picture error stands out from the rest is tried again from 12 other starts
    q=im.flatten(0,1); pic=m.one.pic; y,c=map(torch.cat,zip(*[refine(pic,a,m.pair(a)) for a in q.split(8192)])); shape=(*im.shape[:2],2,2)
    if repair:
        bad=(c>1.2*c.median()+.5).nonzero()[:,0]; v=y.view(shape); torch.manual_seed(1)
        if len(bad):
            i,t=bad//shape[1],bad%shape[1]; a,b=v[i,(t-1).clamp_min(0)],v[i,(t+1).clamp_max(shape[1]-1)]; top=v.abs().amax(); st=[a,b,torch.stack([a[:,0],b[:,0]],1),torch.stack([a[:,0],b[:,1]],1)]+[(torch.rand_like(a)*2-1)*top for _ in range(8)]
            for u in st:
                for k in zip(bad.split(4096),u.split(4096)): n,cn=refine(pic,q[k[0]],k[1],12); ok=cn<c[k[0]]; y[k[0]]=torch.where(ok[:,None,None],n,y[k[0]]); c[k[0]]=torch.where(ok,cn,c[k[0]])
    return keep(y.view(shape)),c.view(shape[:2])
WIDE=float(os.environ.get("WIDE",5)); AT=[0,1,4,5]; GO=[2,3,6,7]
def sharp(pic,y):                                    # how strongly each picture pins down the places it shows: 4x4 per frame
    n=y.shape[0]*y.shape[1]; q=y.reshape(n,2,2); f=lambda a: torch.sigmoid(pic(a)); e=torch.eye(2,device=y.device); J=[]; v=[]
    for b in (0,1):
        for k in (0,1): p,d=torch.func.jvp(f,(q[:,b],),(e[k].expand(n,2),)); J.append(d)
        v.append(p)
    top=(v[0]>=v[1]).float(); J=torch.stack([J[0]*top,J[1]*top,J[2]*(1-top),J[3]*(1-top)],2); return (J.transpose(1,2)@J).view(*y.shape[:2],4,4)
def sharp_(pic,y): return torch.cat([torch.cat([sharp(pic,a[:,t:t+6]) for t in range(0,T,6)],1) for a in y.split(1000)])
def old(m,y): return m.infer(m.to_state(y))
class New:
    """Choose the starting state (8 numbers) and code of each clip so that the imagined path fits everything seen. Places count by how well the picture pins them down.
    The code is held loosely near the codes of ordinary clips: WIDE times as spread out as they are, so directions that never vary stay put."""
    def __init__(s,m,c): s.m=m; s.mu=c.mean(0); C=torch.cov(c.cpu().double().T); u,V=torch.linalg.eigh(C); s.L=(V*u.clamp_min(1e-10).sqrt()*WIDE).float().to(dev); v=m.one.P[-m.one.eye.n:]; s.sc=(v[:,2:].norm(dim=0)/v[:,:2].norm(dim=0)).repeat(2)
    def path(s,x):                                   # x: state at frame 1, then the code in units of the loose prior -> places in frames 0..T-1
        z,c=x[:,:8],s.mu+x[:,8:]@s.L.T; r=torch.cat([z[:,None],s.m.roll(z,c,T-2)],1); return torch.cat([(z[:,AT]-z[:,GO]/s.sc)[:,None],r[...,AT]],1)
    def slopes(s,x):
        n,k=x.shape; X=x[:,None].expand(n,k,k).reshape(-1,k); E=torch.eye(k,device=x.device)[None].expand(n,k,k).reshape(-1,k); p,d=torch.func.jvp(s.path,(X,),(E,)); return p.view(n,k,T,4)[:,0],d.view(n,k,T,4).permute(0,2,3,1)
    def __call__(s,im,y,noise,iters=20):             # three passes: fit, distrusting frames that disagree; look again at every frame from where the path says the balls are; fit again
        im=im.flatten(0,1); pic=s.m.one.pic; shape=y.shape
        for turn in range(3):
            W=sharp_(pic,y); a=[s.search(y,W,noise,iters,c,rough=turn<2,grow=g) for c in (None,old(s.m,y)) for g in (False,True)]+([s.search(y,W,noise,iters,None,rough=turn<2,x0=x)] if turn else [])
            k=torch.stack([q[1] for q in a]).argmin(0); x=torch.stack([q[0] for q in a])[k,torch.arange(len(y),device=dev)]; s.cost=torch.stack([q[1] for q in a]).min(0)[0]
            s.x,s.W=x,W                                  # kept for errbars.py
            if turn==2: break
            p=s.path(x).view(shape).flatten(0,1).clamp(-2.5,2.5); v=y.flatten(0,1); f=v.flip(1); v=torch.where(((f-p).pow(2).sum((1,2))<(v-p).pow(2).sum((1,2)))[:,None,None],f,v)      # same names as the path
            u,cu=zip(*[refine(pic,q,a_) for q,a_ in zip(im.split(8192),p.split(8192))]); u,cu=torch.cat(u),torch.cat(cu); cv=torch.cat([(torch.sigmoid(drawn(pic,b))-q.flatten(1)).pow(2).sum(1) for q,b in zip(im.split(8192),v.split(8192))]); y=torch.where((cu<cv+max(noise,.02)**2)[:,None,None],u,v).view(shape)
        return s.mu+x[:,8:]@s.L.T
    def search(s,y,W,noise,iters,c,rough=False,x0=None,grow=False):        # grow: fit the first 6 frames, then 10, 14 and all of them, so that a bad start can't get stuck on a late frame
        if grow:
            x=x0
            for k in (6,10,14): V=W.clone(); V[:,k:]=0; x,_=s.search(y,V,noise,6,c if x is None else None,True,x)
            return s.search(y,W,noise,iters,None,rough,x)
        W=W/max(noise,.02)**2; o=y.flatten(2); x=torch.zeros(len(y),8+s.L.shape[1],device=dev); x[:,AT]=o[:,1]; x[:,GO]=(o[:,3]-o[:,0])/3*s.sc; x[:,8:]=0 if c is None else torch.linalg.solve(s.L.cpu().double(),(c-s.mu).T.cpu().double()).T.float().to(dev).clamp(-3,3); x=x if x0 is None else x0; pr=torch.ones_like(x); pr[:,:8]=1e-6; lam=torch.full((len(y),),1e-2,device=dev)
        W0=W; CAP=30.       # 4 numbers per frame, so an honest frame rarely disagrees by more than about 15
        def each(x): r=s.path(x)-o; return torch.einsum("bti,btij,btj->bt",r,W0,r)
        def cost(x): e=each(x); return (CAP*torch.log1p(e/CAP) if rough else e).sum(1)+(pr*x*x).sum(1)
        cur=cost(x)
        for _ in range(iters):
            p,J=s.slopes(x); W=W0/(1+each(x)/CAP)[:,:,None,None] if rough else W0; WJ=torch.einsum("btij,btjk->btik",W,J); H=torch.einsum("btik,btil->bkl",J,WJ)+torch.diag_embed(pr); g=torch.einsum("btik,bti->bk",WJ,p-o)+pr*x
            H=H.cpu().double(); D=torch.diag_embed(H.diagonal(dim1=1,dim2=2)); st=torch.linalg.solve(H+lam.cpu().double()[:,None,None]*D,g.cpu().double()[...,None])[...,0].float().to(dev)
            n=x-st; c=torch.nan_to_num(cost(n),nan=1e30); ok=c<cur; x=torch.where(ok[:,None],n,x); cur=torch.where(ok,c,cur); lam=torch.where(ok,lam*.2,lam*6).clamp(1e-7,1e6)
        return x,cur
WORLDS=(("inside the range",{}),("charge -0.001",dict(q=-.001)),("gravity -0.005",dict(g=-.005)))
@torch.no_grad()
def table(f,n,seed,noises,ncal=4000):
    from bound import clips,bound; m,_=load_any(f); m.align=False; cal=worlds(ncal,seed+77); y0,_=spots(m,film_(cal)); c0=old(m,y0); new=New(m,c0); H=cal[:,8:]; out=[]; rms=lambda x:(x**2).mean(0).sqrt()
    for s in noises:
        R0=lin(c0.cpu(),H)
        for i,(name,ch) in enumerate(WORLDS):
            th=worlds(n,seed+i,**ch); im=noisy(th,s,seed+10+i); y,_=spots(m,im); a=(one(old(m,y).cpu())@R0)[:,:3]-th[:,8:]; y,_=spots(m,im,True); a2=(one(old(m,y).cpu())@R0)[:,:3]-th[:,8:]; b=(one(new(im,y,s).cpu())@R0)[:,:3]-th[:,8:]; out.append(dict(noise=s,world=name,old=rms(a).tolist(),old_repaired=rms(a2).tolist(),new=rms(b).tolist(),new_off=(b.abs()>6*s*torch.tensor([1.6e-4,1.6e-3,2.4e-5])/.2).float().mean(0).tolist() if s else None,new_med=b.abs().median(0)[0].tolist(),old_med=a.abs().median(0)[0].tolist(),new_bias=b.mean(0).tolist(),old_bias=a.mean(0).tolist()))
            if name not in B: th64=clips(n,seed+i,**ch); assert (th64.float()-th).abs().max()<1e-6; C_[name]=bound(th64).float(); B[name]=rms(C_[name]).tolist()
            k=out[-1]; BC=C_[name]; torch.manual_seed(0); J=torch.randint(0,n,(1000,n)); ci=lambda e:[[round(v,2) for v in q.tolist()] for q in ((e[J]**2).mean(1).sqrt()/((BC[J]*s)**2).mean(1).sqrt()).kthvalue(25,0)[0:1]+((e[J]**2).mean(1).sqrt()/((BC[J]*s)**2).mean(1).sqrt()).kthvalue(975,0)[0:1]] if s else None; k.update(old_range=ci(a),old_repaired_range=ci(a2),new_range=ci(b),new_typical=(b.abs()/(BC*s)).median(0)[0].tolist() if s else None); k["bound"]=[v*s for v in B[name]]; r=lambda v:" ".join(f"{p/(q+1e-12):7.1f}" for p,q in zip(v,k["bound"])) if s else " ".join(f"{p:.1e}" for p in v); print(f"  noise {s:<5} {name:17s} g,drag,charge  times the bound: old {r(k['old'])} | old, eye repaired {r(k['old_repaired'])} | new {r(k['new'])} | new error {' '.join(f'{v:.1e}' for v in k['new'])} bias {' '.join(f'{v:+.1e}' for v in k['new_bias'])} median error {' '.join(f'{v:.1e}' for v in k['new_med'])} far off {k['new_off']}",flush=True)
    return out
B={}; C_={}
if __name__=="__main__":
    import json; seed0,n=int(sys.argv[1]),int(sys.argv[2]); noises=[float(x) for x in os.environ.get("NOISE","0,.05,.1,.2,.4").split(",")]; ALL={}
    for f in sys.argv[4:]: print(f"\n{f}",flush=True); ALL[f]=table(f,n,seed0,noises); json.dump(ALL,open(sys.argv[3],"w"),indent=1)

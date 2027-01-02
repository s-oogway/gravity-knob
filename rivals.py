"""Tougher rivals on the same clips, the same eye and the same followed places.
python rivals.py tune seed[,seed] kind[:setting] ...   python rivals.py final seed kind:setting ...   Writes runs7/."""
import json; from evaluate6 import *; from twins import *
OUT=os.environ.get("RIVALS","runs7"); ACT=dict(relu=nn.ReLU,silu=nn.SiLU,gelu=nn.GELU)
GRID=dict(                                           # width, depth, activation, learning rate, code size, steps
 ordinary=[(256,3,"relu",2e-3,4,6000),(512,3,"relu",1e-3,4,8000),(512,4,"silu",1e-3,4,8000),(256,3,"silu",2e-3,3,8000),(256,3,"gelu",1e-3,8,8000),(1024,3,"relu",5e-4,4,8000),(512,2,"silu",2e-3,3,8000),(512,4,"relu",1e-3,3,12000)],
 switchboard=[(256,3,"relu",2e-3,4,6000),(512,3,"relu",1e-3,4,8000),(512,3,"silu",1e-3,4,8000),(256,3,"silu",2e-3,3,8000),(256,3,"gelu",1e-3,8,8000),(512,2,"silu",1e-3,3,8000),(256,4,"relu",1e-3,3,8000),(512,3,"silu",1e-3,3,12000)],
 memory=[(128,1,"silu",2e-3,0,6000),(256,1,"silu",1e-3,0,6000),(256,2,"silu",1e-3,0,6000),(64,1,"silu",3e-3,0,6000),(256,1,"relu",2e-3,0,8000),(512,1,"silu",5e-4,0,6000),(128,2,"silu",2e-3,0,8000),(32,1,"silu",3e-3,0,8000),
  (256,1,"silu",2e-3,1,12000),(256,1,"silu",4e-3,1,12000),(512,1,"silu",2e-3,1,12000),(128,1,"silu",4e-3,1,12000),(256,2,"silu",2e-3,1,12000),(256,1,"relu",3e-3,1,20000),(256,1,"relu",2e-3,0,16000)],      # memory, 5th number 1: also handed 10 x the last change, as the others are. From here on added after a review, see Predictions-rivals.md
 told=[(256,3,"relu",1e-3,0,8000),(512,3,"silu",1e-3,0,8000),(1024,3,"relu",5e-4,0,8000),(256,2,"gelu",2e-3,0,8000),(256,3,"silu",1e-3,1,8000),(512,3,"relu",1e-3,1,8000),(256,1,"silu",1e-3,2,8000),(512,2,"silu",5e-4,2,8000),
  (512,3,"relu",1e-3,1,8000,.01),(512,3,"relu",1e-3,1,8000,.1),(256,1,"silu",1e-3,2,12000,.01),(256,1,"silu",1e-3,2,12000,.1),(512,3,"silu",1e-3,0,12000,.1)])      # told, 5th number: 0 whole clip at once, 1 frame pairs averaged, 2 recurrent. A 7th number: weight decay, and the two balls swap names at random while it trains (added after the review)
class Film(nn.Module):                               # every hidden layer is scaled and shifted by the code
    def __init__(s,K,w,d,act): super().__init__(); s.a=act(); s.i=nn.Linear(D2,w); s.h=nn.ModuleList([nn.Linear(w,w) for _ in range(d-1)]); s.m=nn.ModuleList([nn.Linear(K,2*w) for _ in range(d)]); s.o=nn.Linear(w,D2)
    def forward(s,z,c):
        x=s.i(z)
        for k in range(len(s.m)): g,b=s.m[k](c).chunk(2,-1); x=s.a(x*(1+g)+b); x=s.h[k](x) if k<len(s.h) else x
        return s.o(x)
class Rival(nn.Module):
    def __init__(s,kind,cfg,twin):
        super().__init__(); w,d,a,_,K,_=cfg[:6]; A=ACT[a]; s.kind=kind; s.K=K; object.__setattr__(s,"twin",twin); s.reads=True; s.S=None
        if kind=="ordinary": s.pred=mlp(D2+K,w,D2,d,A)
        if kind=="switchboard": s.pred=Film(K,w,d,A)
        if kind in("ordinary","switchboard"): s.code=mlp(2*D2,256,K,2)
        if kind=="memory": s.g=nn.GRU(D2*(1+K),w,d,batch_first=True); s.o=mlp(w+D2,w,D2,1,A)
        if kind=="told": s.g=nn.GRU(2*D2,w,d,batch_first=True) if K==2 else None; s.r=mlp(w,w,3,1,A) if K==2 else mlp(2*D2,w,w,d-1,A) if K==1 else mlp(16*D2,w,3,d,A); s.r2=mlp(w,w,3,1,A) if K==1 else None; s.register_buffer("mu",torch.zeros(3)); s.register_buffer("sd",torch.ones(3))
    see=lambda s,p: s.twin.see(p)
    where=lambda s,z: s.twin.where(z)
    pair_=staticmethod(lambda z: torch.cat([z[:,:-1],(z[:,1:]-z[:,:-1])*10],-1))
    def feed(s,z,last=None): return z if s.K==0 else torch.cat([z,10*(z-torch.cat([z[:,:1] if last is None else last,z[:,:-1]],1))],-1)      # memory's input
    def told(s,z): return s.r(z.flatten(1)) if s.K==0 else s.r2(s.r(s.pair_(z)).mean(1)) if s.K==1 else s.r(s.g(s.pair_(z))[0][:,-1])
    def infer(s,z,ph=None):
        if s.kind=="memory": return s.g(s.feed(z))[1][-1]
        if s.kind=="told": return s.told(z)*s.sd+s.mu
        return s.code(s.pair_(z)).mean(1)
    def step(s,z,c): return z+.1*(s.pred(torch.cat([z,c],-1)) if s.kind=="ordinary" else s.pred(z,c))
    def roll(s,z,c,n):
        o=[]
        for _ in range(n): z=s.step(z,c); o.append(z)
        return torch.stack(o,1)
def train(m,z,ph,seed,cfg,B=1024,n=12):
    torch.manual_seed(seed+1000); lr,steps=cfg[3],int(os.environ.get("STEPS",cfg[5])); P=[p for p in m.parameters() if p.requires_grad]; o=torch.optim.AdamW(P,lr,weight_decay=cfg[6] if len(cfg)>6 else 1e-5); t=time.time(); ph=ph.to(dev)
    if m.kind=="told": m.mu.copy_(ph.mean(0)); m.sd.copy_(ph.std(0))
    for i in range(steps):
        for g in o.param_groups: g["lr"]=lr*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*i/steps)).item()))+1e-5
        j=torch.randint(0,len(z),(B,),device=dev); q=z[j]; late=i>=.7*steps
        if len(cfg)>6: q=torch.where(torch.rand(B,1,1,device=dev)<.5,torch.cat([q[...,4:],q[...,:4]],-1),q)
        if m.kind=="told": l=F.mse_loss(m.told(q),(ph[j]-m.mu)/m.sd)
        elif m.kind=="memory":
            h,_=m.g(m.feed(q[:,:-1])); l=F.smooth_l1_loss(q[:,:-1]+.1*m.o(torch.cat([h,q[:,:-1]],-1)),q[:,1:],beta=.02)
            if late:                                 # watch 8 frames, then carry on alone
                h,s=m.g(m.feed(q[:,:8])); y,x,out=h[:,-1],q[:,7],[]
                for _ in range(8): old=x; x=x+.1*m.o(torch.cat([y,x],-1)); out.append(x); h,s=m.g(m.feed(x[:,None],old[:,None]),s); y=h[:,0]
                l=l+.3*F.smooth_l1_loss(torch.stack(out,1),q[:,8:],beta=.02)
        else:
            c=m.infer(q); l=F.smooth_l1_loss(m.step(q[:,:-1],c[:,None].expand(-1,15,-1)),q[:,1:],beta=.02)
            if late: l=l+.3*F.smooth_l1_loss(m.roll(q[:,0],c,n),q[:,1:n+1],beta=.02)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(P,1.); o.step()
    return m.eval(),l.item(),time.time()-t
def world(n,seed,**ch):                              # -> places and true forces; frames as in measure.py
    _,_,ph=throws2(n,seed); p0=throws2(n,seed)[0][:,0]; ph=ph.clone()
    for a,v in ch.items(): ph[:,NAMES.index(a)]=v
    torch.manual_seed(seed+1); v=(torch.rand(n,2,2,device=dev)*2-1)*.06; return fly2(p0,v,ph,T)[0],ph
class Bench:                                         # the same clips for everyone with this seed
    @torch.no_grad()
    def __init__(s,seed,test):
        s.twin,_=load_twin(f"runs6/grow_{seed}.pt"); s.twin.align=False; p=f"{OUT}/z_{seed}.pt"; os.makedirs(OUT,exist_ok=True); s.seed=seed; s.test=test
        if not os.path.exists(p): pos,_,ph=throws2(40000,seed+50); torch.save(dict(z=s.twin.see(pos).cpu(),ph=ph.cpu()),p)
        k=torch.load(p); s.z,s.ph=k["z"].to(dev),k["ph"]; pa,_,s.hc=throws2(4000,test); s.zc=s.twin.see(pa); s.hc=s.hc.cpu()
        s.w={n:(s.twin.see(x),x,h.cpu()) for n,ch in (("inside",{}),("attract",dict(q=-.001)),("gravity up",dict(g=-.005))) for x,h in [world(1000,test+1,**ch)]}
        P,V,H=throws2(1000,test+2); s.twin.align=True; s.im=(s.twin.see(P),P,V,H); s.twin.align=False
    @torch.no_grad()
    def score(s,m,knob):
        m.twin_=None; told=getattr(m,"kind","")=="told"; cc=m.infer(s.zc).cpu(); R0=None if told else lin(cc,s.hc); rd=lambda z:(m.infer(z).cpu() if told else (one(m.infer(z).cpu())@R0)[:,:3]); r={}
        for n,(z,_,h) in s.w.items(): e=rd(z); r[n]=dict(rmse=(e-h).pow(2).mean(0).sqrt().tolist(),read=e.mean(0).tolist(),sign=(e.sign()==h.sign()).float().mean(0).tolist())
        if knob:
            z,P,V,H=s.im; sd=s.hc.std(0); A=(lin((s.hc-s.hc.mean(0))/sd,cc)[:3]/sd[:,None]).to(dev); c=m.infer(z); est=(one(c.cpu())@R0)[:,:3].to(dev)
            def sync(z,c,c2): e=m.step(z,c2)-m.step(z,c); return z-HALF*e*torch.tensor([0,0,1,1]*2,device=dev)
            for n,i,v in (("attract",2,-.001),("gravity up",0,-.005),("ordinary",None,0)):
                q,t=H.clone(),est.clone()
                if i is not None: q[:,i]=v; t[:,i]=v
                true=fly2(P[:,-1],V[:,-1],q,21)[0][:,1:]; c2=c+(t-est)@A if i is not None else c; w=s.twin.where(m.roll(sync(z[:,-1],c,c2),c2,20)); r[n if i is not None else "ordinary"]=dict(r.get(n,{}),imagine=(w-true).norm(dim=-1).mean().item())
        return r
    @torch.no_grad()
    def classical(s):                                # true equations, unknown start and forces, fitted to the followed places. 7 starting guesses, each fitted to the first 4, 7, 11, then all frames; a badly followed frame counts less; the best fit wins
        out={}
        for n,(z,_,h) in s.w.items():
            y=s.twin.where(z).detach().cpu().double(); N,k=y.shape[:2]; o=y.flatten(1); best=None
            for g0,q0 in ((.002,.0006),(.002,0.),(.002,-.0006),(-.003,.0006),(-.003,-.0006),(.002,.0015),(.002,-.0015)):
                th=torch.cat([y[:,0].flatten(1),(y[:,1]-y[:,0]).flatten(1),torch.tensor([[g0,.02,q0]]).double().expand(N,3)],1)
                for m,it in ((4,6),(7,8),(11,10),(k,20)): th,c=fit(o[:,:4*m],th,m,it)
                best=(th,c) if best is None else (torch.where((c<best[1])[:,None],th,best[0]),torch.minimum(c,best[1]))
            e=best[0][:,8:].float(); m=(e-h).abs(); out[n]=dict(rmse=(e-h).pow(2).mean(0).sqrt().tolist(),median=m.median(0)[0].tolist(),p99=m.quantile(.99,0).tolist(),read=e.mean(0).tolist(),sign=(e.sign()==h.sign()).float().mean(0).tolist(),leftover_big=((best[1]/k)>.1).float().mean().item())
        return out
def fit(o,th,k,iters,soft=.003):                     # damped least squares; each place counts log(1 + (miss/soft)^2), so a lost frame can't drag the fit
    import bound as Bd; f=lambda q: fly2(q[:,:4].view(-1,2,2),q[:,4:8].view(-1,2,2),q[:,8:],k)[0].flatten(1); cost=lambda r: torch.nan_to_num(torch.log1p((r/soft)**2).sum(1),nan=1e30); lam=torch.full((len(th),),1e-3).double(); cur=cost(f(th)-o)
    for _ in range(iters):
        p,J=Bd.slopes(f,th); J=torch.nan_to_num(J*Bd.SCALE); r=torch.nan_to_num(o-p); w=1/(1+(r/soft)**2)/soft**2; H=(J*w[...,None]).transpose(1,2)@J; g=J.transpose(1,2)@(w*r)[...,None]
        st=torch.linalg.solve(H+lam[:,None,None]*torch.diag_embed(H.diagonal(dim1=1,dim2=2)+1e-9)+1e-12*torch.eye(11).double(),g)[...,0]*Bd.SCALE; c=cost(f(th+st)-o); ok=c<cur; th=torch.where(ok[:,None],th+st,th); cur=torch.where(ok,c,cur); lam=torch.where(ok,lam*.2,lam*5).clamp(1e-10,1e8)
    return th,cur
def line(tag,r): print(f"{tag:22s} charge error: inside {r['inside']['rmse'][2]:.1e} attract {r['attract']['rmse'][2]:.1e} (reads {r['attract']['read'][2]:+.5f}, right sign {r['attract']['sign'][2]:.1%}) gravity-up error {r['gravity up']['rmse'][0]:.1e}"+(f" | imagine attract {r['attract']['imagine']:.3f} gravity up {r['gravity up']['imagine']:.3f} ordinary {r['ordinary']['imagine']:.3f}" if 'imagine' in r['attract'] else ''),flush=True)
if __name__=="__main__":
    mode,seeds=sys.argv[1],[int(x) for x in sys.argv[2].split(",")]; TUNED=3*10**6; test=int(os.environ.get("TEST",TUNED)); assert mode!="final" or test!=TUNED,"final needs clips that were not used for tuning: set TEST"
    for seed in seeds:
        B=Bench(seed,test); p=f"{OUT}/{mode}_{seed}.json"; R=json.load(open(p)) if os.path.exists(p) else {}; assert R.get("_clips",TUNED if R else test)==test,f"{p} holds scores from other clips"; R["_clips"]=test; print(f"\nseed {seed}, clips {test}",flush=True)
        todo=[(k.split(":")[0],int(i)) for k in sys.argv[3:] for i in (k.split(":")[1].split("+") if ":" in k else range(len(GRID[k])) if k in GRID else [0])]
        for kind,i in todo:
            tag=f"{kind}:{i}"
            if tag in R: assert kind not in GRID or R[tag]["cfg"]==list(GRID[kind][i]),f"{tag} was run with other settings"; continue
            if kind=="ours": r=B.score(B.twin,True)
            elif kind=="classical": r=B.classical()
            else:
                cfg=GRID[kind][i]; torch.manual_seed(seed); m=Rival(kind,cfg,B.twin).to(dev); m,l,sec=train(m,B.z,B.ph,seed,cfg); r=B.score(m,kind in("ordinary","switchboard")); r.update(cfg=cfg,loss=l,sec=round(sec))
                if mode=="final": torch.save(dict(kind=kind,cfg=cfg,state=m.state_dict()),f"{OUT}/final_{seed}_{kind}_{i}.pt")
            R[tag]=r; json.dump(R,open(p,"w"),indent=1); line(tag,r)

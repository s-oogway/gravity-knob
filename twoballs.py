"""Two balls that repel, soft box. python twoballs.py seed steps kind [kind ...]  Writes runs5/."""
import softbox as SB; from softbox import *
SLOT=float(os.environ.get("SLOT",1)); THRIFT=float(os.environ.get("THRIFT",.1)); D2=8; SOFT=.15; RANGE=dict(g=(.001,.005),d=(0.,.04),q=(.0002,.001)); NAMES=list(RANGE)
def fly2(p,v,ph,n):                                  # p,v: (N,2 balls,2)
    h=1/SUB; out=[p]; vs=[v]; lo,hi=R+CUSH,1-R-CUSH; g,d,q=(ph[:,i,None,None] for i in range(3)); down=torch.tensor([0.,1.],device=p.device)
    for _ in range(n-1):
        for _ in range(SUB):
            s=p[:,:1]-p[:,1:]; f=q*s/((s**2).sum(-1,keepdim=True)+SOFT**2)**1.5; a=SPRING*((lo-p).clamp_min(0)-(p-hi).clamp_min(0))+g*down+torch.cat([f,-f],1); v=v*(1-d*h)+a*h; p=p+v*h
        out.append(p); vs.append(v)
    return torch.stack(out,1),torch.stack(vs,1)      # (N,T,2,2)
def throws2(n,seed,frames=T):
    torch.manual_seed(seed); ph=torch.stack([torch.rand(n,device=dev)*(b-a)+a for a,b in RANGE.values()],1); p=torch.rand(n,2,2,device=dev)*(1-2*R)+R; v=(torch.rand(n,2,2,device=dev)*2-1)*.06
    return (*fly2(p,v,ph,frames),ph)
class Two(nn.Module):
    def __init__(s,kind,one,K=int(os.environ.get("CODE",4))):
        super().__init__(); s.reads=kind.startswith("concat"); s.given=kind.startswith("concat_true") or kind=="true_push"; K=3 if s.given else 5 if kind=="slots" else 6 if kind=="grow" else K; s.kind,s.one,s.K=kind,one,K      # one: single-ball World, used only for its eye, state axes and picture drawer
        s.pred=mlp(D2+K,256,D2,3,nn.SiLU if "silu" in kind else nn.ReLU) if s.reads else mlp(D2,256,D2*(1 if kind=="push" else K-1 if kind in("slots","grow") else K+1),3,nn.ReLU); s.B=nn.Parameter(torch.randn(K,D2)*.3) if kind=="push" else None; s.S=nn.Parameter(torch.randn(2,D2)*.3) if kind in("slots","grow") else None; s.code=mlp(2*D2,256,K,2) if kind=="concat" else None; s.old=Two("solve",one,K) if kind=="concat_solved" else None; s.register_buffer("cm",torch.zeros(K)); s.register_buffer("cs",torch.ones(K))      # concat_true is handed the true (g, drag, charge); concat_solved reads the codes of a frozen solve model
    fit=World.fit
    def see(s,pos): return torch.cat([torch.cat([s.one.encode(render(q[:,:,b])) for q in pos.split(128)]) for b in (0,1)],-1)
    def where(s,z):                                  # drawn pictures -> centre of each ball
        f=lambda y: torch.nan_to_num(centre(torch.nan_to_num(torch.sigmoid(s.one.decode(y)))),nan=.5)
        return torch.stack([torch.cat([f(q[...,4*b:4*b+4]) for q in z.split(100)]) for b in (0,1)],-2)
    def parts(s,z):
        f=s.pred(z)*.1
        if s.B is not None: return f,(s.B*.1).expand(*z.shape[:-1],s.K,D2)
        if s.S is not None: f=f.view(*z.shape[:-1],s.K-1,D2); return f[...,0,:],torch.cat([f[...,1:,:],(s.S*.1).expand(*z.shape[:-1],2,D2)],-2)      # varying slots first, then 2 constant ones
        f=f.view(*z.shape[:-1],s.K+1,D2); return f[...,0,:],f[...,1:,:]
    def infer(s,z,ph=None):
        if s.given: return (ph-s.cm)/s.cs
        if s.old is not None: return (s.old.infer(z)-s.cm)/s.cs
        d=z[:,1:]-z[:,:-1]
        if s.code is not None: return s.code(torch.cat([z[:,:-1],d*10],-1)).mean(1)
        f0,f=s.parts(z[:,:-1]); return s.fit(f,d-f0,torch.ones(z.shape[0],z.shape[1]-1,device=z.device))
    def step(s,z,c):
        if s.reads: return z+.1*s.pred(torch.cat([z,c],-1))
        f0,f=s.parts(z); return z+f0+(c[...,None]*f).sum(-2)
    roll=World.roll
def train2(m,z,seed,steps,ph,B=1024,n=12,lr=2e-3,ramp=0,late=.7):
    torch.manual_seed(seed+1000); P=[*m.pred.parameters()]+([*m.code.parameters()] if m.code else [])+([m.B] if m.B is not None else [])+([m.S] if m.S is not None else []); o=torch.optim.AdamW(P,lr,weight_decay=1e-5); t=time.time(); m.log=[]
    for i in range(steps):
        for g in o.param_groups: w=SLOT*min(1,i/ramp) if ramp else SLOT; g["lr"]=lr*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*i/steps)).item()))+1e-5
        j=torch.randint(0,len(z),(B,),device=dev); q=z[j]; c=m.infer(q,ph[j]); l=F.smooth_l1_loss(m.step(q[:,:-1],c[:,None].expand(-1,q.shape[1]-1,-1)),q[:,1:],beta=.02)
        if not m.reads:
            _,f=m.parts(q[:,:-1]); l=l+(w*(c[:,None,:-2,None]*f[...,:-2,:]).sum(-2).pow(2).mean() if m.S is not None else PEN*(c[:,None,:,None]*f).sum(-2).pow(2).mean())
            if m.kind=="calm": pool=f.flatten(0,1); far=pool[torch.randint(0,len(pool),(B,16),device=dev)]; l=l+CALM*(c[:,None,:,None]*far).sum(-2).var(1).mean()
            if m.kind=="thrift": l=l+THRIFT*((c**2).mean(0)*f.flatten(0,1).var(0).sum(-1)+1e-8).sqrt().sum()      # f: states x K x D2
        if i>=late*steps: l=l+.3*F.smooth_l1_loss(m.roll(q[:,0],c,n),q[:,1:n+1],beta=.02)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(P,1.); o.step()
        if i%1000==0 or i==steps-1:
            with torch.no_grad(): c=m.infer(z[:2000],ph[:2000]).cpu()
            X=torch.cat([c,torch.ones(2000,1)],1); y=ph[:2000].cpu(); w=torch.linalg.lstsq(X[:1200],y[:1200],driver="gelsd").solution; r2=(1-((y[1200:]-X[1200:]@w)**2).sum(0)/((y[1200:]-y[1200:].mean(0))**2).sum(0)).tolist()
            m.log.append(dict(step=i,loss=l.item(),r2=r2)); print(f"{m.kind} s{seed} {i} loss {l.item():.5f} R2 g {r2[0]:.3f} drag {r2[1]:.3f} charge {r2[2]:.3f} {time.time()-t:.0f}s",flush=True)
    return m.eval()
@torch.no_grad()
def share(eye): torch.manual_seed(99); u=torch.linalg.eigvalsh(torch.cov(eye.see(render(torch.rand(4000,2,device=dev)*(1-2*R)+R)).cpu().T)); return (u[-2:].sum()/u.sum()).item()
def get_eye(n):
    p=f"runs3/eye_{n}.pt"; os.makedirs("runs3",exist_ok=True)
    if not os.path.exists(p): torch.save(world2.train_eye("places",n,2500).state_dict(),p)
    eye=Eye("places").to(dev); eye.load_state_dict(torch.load(p,map_location=dev)); return eye.eval().requires_grad_(False)
def single(seed):                                   # eye check (added after seed 5 failed, needs no labels): position must fill the top 2 directions, or train another eye. EYE=n forces an eye.
    n=int(os.environ.get("EYE",seed)); eye=get_eye(n)
    while "EYE" not in os.environ and share(eye)<.99: print(f"eye {n} fails the check ({share(eye):.3f}), training another",flush=True); n+=100; eye=get_eye(n)
    torch.manual_seed(seed); w=World("solve",eye).to(dev); pos,_,_=SB.throws(10000,seed+50); k=torch.cat([w.look(render(q)) for q in pos.split(128)]); w.fit_state(k); return w.eval().requires_grad_(False)
def load2(f): k=torch.load(f,map_location=dev); m=Two(k["kind"],World("solve",Eye("places")),k["K"]).to(dev); bad=m.load_state_dict(k["state"],strict=False); assert all(x.split('.')[-1] in('cm','cs') for x in bad.missing_keys) and not bad.unexpected_keys,bad; return m.eval(),k
if __name__=="__main__":
    seed,steps=int(sys.argv[1]),int(sys.argv[2]); out=os.environ.get("OUT","runs5"); os.makedirs(out,exist_ok=True); w=single(seed); pos,_,ph=throws2(40000,seed+50)
    with torch.no_grad(): z=Two("solve",w).to(dev).see(pos)
    for kind in sys.argv[3:]:
        torch.manual_seed(seed); m=Two(kind,w).to(dev)
        if kind=="grow":                             # start from the trained solve model, then move what is the same everywhere into constant slots
            old=torch.load(f"{os.environ.get('FROM','runs5')}/solve_{seed}.pt",map_location=dev)["state"]; m.load_state_dict({**m.state_dict(),**old,"S":m.S.data*.3,"cm":m.cm,"cs":m.cs}); train2(m,z,seed,steps,ph,lr=1e-3,ramp=steps//2,late=0)
        else:
            if m.given: m.cm.copy_(ph.mean(0)); m.cs.copy_(ph.std(0))
            if m.old is not None: m.old.load_state_dict(torch.load(f"{os.environ.get('FROM','runs5')}/solve_{seed}.pt",map_location=dev)["state"],strict=False); m.old.requires_grad_(False); c=m.old.infer(z).detach(); m.cm.copy_(c.mean(0)); m.cs.copy_(c.std(0))
            train2(m,z,seed,steps,ph)
        torch.save(dict(kind=kind,K=m.K,seed=seed,state=m.state_dict(),log=m.log),f"{out}/{kind}_{seed}.pt")

"""Two-stage world model. Stage 1 learns to see (frame <-> where things are). Stage 2 learns how things move, and solves for the hidden physics of each video."""
import sys,time,json,torch,torch.nn as nn,torch.nn.functional as F
from world import *
CTX,ROLL,D=14,12,4; import os; dev=os.environ.get("DEV","mps")
def mlp(a,h,b,n,act=nn.SiLU):
    L=[nn.Linear(a,h),act()]
    for _ in range(n-1): L+=[nn.Linear(h,h),act()]
    return nn.Sequential(*L,nn.Linear(h,b))
class Eye(nn.Module):
    def __init__(s,kind="places",M=4):
        super().__init__(); M=1 if kind=="places1" else M; s.kind=kind; s.n=2*M; s.register_buffer("g",(torch.arange(32)+.5)/32)
        if kind.startswith("places"): s.f=nn.Sequential(nn.Conv2d(1,8,5,1,2),nn.SiLU(),nn.Conv2d(8,M,1)); s.t=nn.Parameter(torch.tensor(1.))
        else: s.f=mlp(1024,512,s.n,2)
        s.dec=nn.Sequential(nn.Linear(s.n,256),nn.SiLU(),nn.Linear(256,512),nn.SiLU(),nn.Linear(512,1024))
    def see(s,x):
        if not s.kind.startswith("places"): return s.f(x.flatten(1)*2-1)
        w=(s.f(x[:,None]*2-1).flatten(2)*s.t.exp()).softmax(-1).view(len(x),-1,32,32); return torch.cat([(w.sum(2)*s.g).sum(-1),(w.sum(3)*s.g).sum(-1)],1)*2-1
    def draw(s,k): return s.dec(k.reshape(-1,s.n)).view(*k.shape[:-1],32,32)
def train_eye(kind,seed,steps=3000):
    torch.manual_seed(seed); e=Eye(kind).to(dev); o=torch.optim.AdamW(e.parameters(),2e-3,weight_decay=1e-5); t=time.time()
    for i in range(steps):
        for g in o.param_groups: g["lr"]=2e-3*min(1,i/100)*(1-i/steps)+1e-5
        x=render(torch.rand(512,2,device=dev)*(1-2*R)+R); l=F.binary_cross_entropy_with_logits(e.draw(e.see(x)),x); o.zero_grad(); l.backward(); o.step()
    print(f"eye {kind} {seed}: picture loss {l.item():.4f}, {time.time()-t:.0f}s",flush=True); return e.eval().requires_grad_(False)
class World(nn.Module):
    def __init__(s,kind,eye,K=3):
        super().__init__(); K=2 if kind.startswith("push") else K; s.kind,s.K,s.eye=kind,K,eye; s.register_buffer("mu",torch.zeros(3*eye.n)); s.register_buffer("P",torch.zeros(3*eye.n,D)); s.pic=nn.Sequential(nn.Linear(2,128),nn.SiLU(),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,1024))
        s.S=nn.Parameter(torch.randn(2,D)*.3) if kind=="slots_solve" else None; s.K=K=5 if s.S is not None else K
        s.pred=nn.Linear(D,D) if "linear" in kind else mlp(D,256,D*(K-1),3,nn.ReLU) if s.S is not None else mlp(D+K,256,D,3,nn.ReLU) if kind.startswith("concat") else mlp(D,256,D*(1 if kind.startswith("push") else K+1),3,nn.ReLU); s.B=nn.Parameter(torch.randn(K,D)*.3) if kind.startswith("push") else None; s.code=None if kind.endswith("solve") else mlp(2*D,256,K,2)
    def look(s,im): return torch.cat([s.eye.see(q) for q in im.flatten(0,1).split(4096)]).view(*im.shape[:2],-1)
    def stack(s,k): return torch.cat([k[:,:-2],k[:,1:-1],k[:,2:]],-1)
    def fit_state(s,k,steps=2500):        # state = the 2 directions in which single looks vary most, and how fast those 2 numbers change. Then learn to draw from the 2 numbers.
        n=s.eye.n; x=k.flatten(0,1).cpu().double(); mu=x.mean(0); u,v=torch.linalg.eigh(torch.cov(x.T)); v=v.flip(1)[:,:2]; s.spec=(u.flip(0)/u.sum())[:6].tolist(); s.mu.copy_(mu.repeat(3).float())
        y=x@v; sp=y.std(0); dy=((k[:,1:]-k[:,:-1]).flatten(0,1).cpu().double()@v).std(0); P=torch.zeros(3*n,D).double(); P[2*n:,:2]=v/sp; P[2*n:,2:]=v/dy; P[n:2*n,2:]=-v/dy; s.P.copy_(P.float())
        o=torch.optim.AdamW(s.pic.parameters(),2e-3)
        for i in range(steps):
            for g in o.param_groups: g["lr"]=2e-3*min(1,i/100)*(1-i/steps)+1e-5
            im=render(torch.rand(512,2,device=dev)*(1-2*R)+R); q=((s.eye.see(im)-s.mu[:n])@s.P[2*n:,:2]).detach(); l=F.binary_cross_entropy_with_logits(s.pic(q),im.flatten(1)); o.zero_grad(); l.backward(); o.step()
        print(f"picture loss from 2 numbers {l.item():.4f}",flush=True)
    def state(s,k): return (s.stack(k)-s.mu)@s.P
    def encode(s,im): return s.state(s.look(im))
    def decode(s,z): return s.pic(z[...,:2].reshape(-1,2)).view(*z.shape[:-1],32,32)
    def parts(s,z):
        if s.B is not None: return s.pred(z)*.1,(s.B*.1).expand(*z.shape[:-1],s.K,D)
        if s.S is not None: f=s.pred(z.reshape(-1,D)).view(*z.shape[:-1],s.K-1,D)*.1; return f[...,0,:],torch.cat([f[...,1:,:],(s.S*.1).expand(*z.shape[:-1],2,D)],-2)
        f=s.pred(z.reshape(-1,D)).view(*z.shape[:-1],s.K+1,D)*.1; return f[...,0,:],f[...,1:,:]
    def infer(s,z):
        d=z[:,1:]-z[:,:-1]
        if not s.kind.endswith("solve"): return s.code(torch.cat([z[:,:-1],d*10],-1)).mean(1)
        f0,f=s.parts(z[:,:-1]); r=d-f0; w=torch.ones_like(r[...,0])
        for it in range(4 if s.kind.endswith("rsolve") else 1):
            if it:                          # trust a moment less the more it still surprises the model (wall hits); weights carry no gradient
                e=(r-(c[:,None,:,None]*f).sum(-2)).norm(dim=-1).detach(); w=1/(1+(e/(2*e.median(1,keepdim=True).values+1e-3))**2)**2
            c=s.fit(f,r,w)
        return c
    def fit(s,f,r,w):
        w=w/w.sum(1,keepdim=True); A=torch.einsum("bt,btkd,btjd->bkj",w,f,f)+1e-6*torch.eye(s.K,device=r.device); b=torch.einsum("bt,btkd,btd->bk",w,f,r); M=torch.cat([A,b[:,:,None]],2)
        for i in range(s.K): p=M[:,i:i+1]/M[:,i:i+1,i:i+1]; e=M[:,:,i:i+1].clone(); e[:,i]=0; M=M-e*p; M=torch.cat([M[:,:i],p,M[:,i+1:]],1)
        return M[:,:,-1]
    def step(s,z,c):
        if s.kind.startswith("concat"): return z+.1*s.pred(torch.cat([z,c],-1))
        f0,f=s.parts(z); return z+f0+(c[...,None]*f).sum(-2)
    def roll(s,z,c,n):
        o=[]
        for _ in range(n): z=s.step(z,c); o.append(z)
        return torch.stack(o,1)
def data(m,N,seed,T=CTX+ROLL+3+8):
    torch.manual_seed(seed); ph=sample_phys(N,dev); pos,_=simulate(*sample_start(N,dev),ph,T); return torch.cat([m.look(render(q)) for q in pos.split(128)]),ph
def train_world(m,k,seed,steps,B=1024,ph=None):
    torch.manual_seed(seed+1000); z=torch.cat([m.state(q) for q in k.split(5000)]); P=[*m.pred.parameters()]+([*m.code.parameters()] if m.code else []); o=torch.optim.AdamW(P,2e-3,weight_decay=1e-5); t=time.time(); W=CTX+1+ROLL; log=[]
    for i in range(steps):
        for g in o.param_groups: g["lr"]=2e-3*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*i/steps)).item()))+1e-5
        long=i>=int(.85*steps); n=ROLL if long else 1; w=CTX+1+n; q=z[torch.randint(0,len(z),(B,),device=dev)]; t0=int(torch.randint(0,z.shape[1]-w+1,(1,))); q=q[:,t0:t0+w]; c=m.infer(q[:,:CTX+1])
        if m.B is not None:                 # the knob learns only from calm moments; the default guess F0 learns from every moment
            f0,f=m.parts(q[:,:-1]); push=(c[:,None,:,None]*f).sum(-2); e=(q[:,1:]-q[:,:-1]-f0-push).norm(dim=-1,keepdim=True).detach(); tr=1/(1+(e/(2*e.median(1,keepdim=True).values+1e-3))**2)**2
            l=F.smooth_l1_loss(q[:,:-1]+f0+tr*push+(1-tr)*push.detach(),q[:,1:],beta=.02)
            if long:
                y=q[:,CTX]; ps=push[:,0].detach(); out=[]
                for _ in range(n): y=y+m.pred(y)*.1+ps; out.append(y)
                l=l+.3*F.smooth_l1_loss(torch.stack(out,1),q[:,CTX+1:],beta=.02)
        else:
            l=F.smooth_l1_loss(m.step(q[:,:-1],c[:,None].expand(-1,w-1,-1)),q[:,1:],beta=.02)
            if long: l=l+.3*F.smooth_l1_loss(m.roll(q[:,CTX],c,n),q[:,CTX+1:],beta=.02)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(P,1.); o.step()
        if i%1000==0 or i==steps-1:
            r=dict(step=i,loss=round(l.item(),6),sec=round(time.time()-t))
            if ph is not None:
                with torch.no_grad(): c=m.infer(z[:2000,:CTX+1]).cpu()
                X=torch.cat([c,torch.ones(2000,1)],1); y=ph[:2000].cpu(); w=torch.linalg.lstsq(X[:1200],y[:1200]).solution; r["r2"]=[round(v,3) for v in (1-((y[1200:]-X[1200:]@w)**2).sum(0)/((y[1200:]-y[1200:].mean(0))**2).sum(0)).tolist()]
            log.append(r); print(r,flush=True)
    m.log=log; return m.eval()

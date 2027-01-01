import os,sys,time,json,torch,torch.nn as nn,torch.nn.functional as F
from world import *
D,K,CTX,ROLL=int(os.environ.get("D",4)),4,14,12
def mlp(a,h,b,n=2):
    L=[nn.Linear(a,h),nn.SiLU()]
    for _ in range(n-1): L+=[nn.Linear(h,h),nn.SiLU()]
    return nn.Sequential(*L,nn.Linear(h,b))
GROUND=int(os.environ.get("GROUND",1)); GW=10.
SPATIAL=int(os.environ.get("SPATIAL",1))
class Places(nn.Module):                   # frame -> where each of M feature maps is, on average (spatial soft-argmax)
    def __init__(s,M=4):
        super().__init__(); s.f=nn.Sequential(nn.Conv2d(1,8,5,1,2),nn.SiLU(),nn.Conv2d(8,M,1)); s.t=nn.Parameter(torch.tensor(1.)); s.register_buffer("c",(torch.arange(32)+.5)/32)
    def forward(s,x):                      # B,32,32 -> B,2M
        w=(s.f(x[:,None]*2-1).flatten(2)*s.t.exp()).softmax(-1).view(len(x),-1,32,32); return torch.cat([(w.sum(2)*s.c).sum(-1),(w.sum(3)*s.c).sum(-1)],1)*2-1
class Model(nn.Module):
    def __init__(s,kind):
        super().__init__(); s.kind=kind
        s.enc=nn.Sequential(nn.Flatten(),nn.Linear(3072,512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),nn.Linear(256,D))
        if SPATIAL: s.enc=Places(); s.lin=nn.Linear(24,D)
        s.code=mlp(2*D,256,2*K); s.cn=nn.BatchNorm1d(K,affine=False)
        s.K=3 if kind=="solve" else K; s.pred=mlp(D+K,512,D,3) if kind=="concat" else mlp(D,512,D if kind=="additive" else D*(s.K+1),3); s.B=nn.Linear(K,D,bias=False) if kind=="additive" else None
        s.dec=nn.Sequential(nn.Linear(D,256),nn.SiLU(),nn.Linear(256,512),nn.SiLU(),nn.Linear(512,3072))
    def encode(s,im):                      # im B,T,S,S -> B,T-2,D ; state t sees frames t..t+2
        if SPATIAL: k=s.enc(im.flatten(0,1)).view(*im.shape[:2],-1); return s.lin(torch.cat([k[:,:-2],k[:,1:-1],k[:,2:]],-1))
        x=torch.stack([im[:,:-2],im[:,1:-1],im[:,2:]],2); B,T=x.shape[:2]; return s.enc(x.flatten(0,1)*2-1).view(B,T,D)
    def solve(s,z,lam=1e-4):                # c = argmin sum_t |z[t+1]-z[t]-F0(z[t]) - F(z[t]) c|^2 + lam |c|^2
        B,T=z.shape[0],z.shape[1]-1; f=s.pred(z[:,:-1].reshape(-1,D)).view(B,T,s.K+1,D); r=z[:,1:]-z[:,:-1]-f[:,:,0]; F=f[:,:,1:]
        A=torch.einsum("btkd,btjd->bkj",F,F)/T+lam*torch.eye(s.K,device=z.device); b=torch.einsum("btkd,btd->bk",F,r)/T; M=torch.cat([A,b[:,:,None]],2)
        for i in range(s.K):                 # Gauss-Jordan; A is positive definite, so no pivoting is needed
            p=M[:,i:i+1]/M[:,i:i+1,i:i+1]; e=M[:,:,i:i+1].clone(); e[:,i]=0; M=M-e*p; M=torch.cat([M[:,:i],p,M[:,i+1:]],1)
        return M[:,:,-1]
    def infer(s,z):
        if s.kind=="solve": return s.solve(z)
        v,w=s.code(torch.cat([z[:,:-1],z[:,1:]-z[:,:-1]],-1)).chunk(2,-1); w=w.softmax(1); return s.cn((v*w).sum(1))
    def step(s,z,c):
        if s.kind=="concat": return z+s.pred(torch.cat([z,c],-1))
        if s.kind=="additive": return z+s.pred(z)+s.B(c)
        f=s.pred(z).view(-1,s.K+1,D); return z+f[:,0]+(c[:,:,None]*f[:,1:]).sum(1)
    def roll(s,z,c,n):
        o=[]
        for _ in range(n): z=s.step(z,c); o.append(z)
        return torch.stack(o,1)
    def decode3(s,z): return s.dec(z.reshape(-1,D)).view(*z.shape[:-1],3,32,32)
    def decode(s,z): return s.decode3(z)[...,2,:,:]
def vic(z):
    z=z.reshape(-1,z.shape[-1]); z=z-z.mean(0); v=F.relu(1-(z.var(0)+1e-4).sqrt()).mean(); C=z.T@z/(len(z)-1); return v,(C.fill_diagonal_(0)**2).sum()/z.shape[1]
@torch.no_grad()
def monitor(m,dev):                       # for the log only: how well the code predicts hidden gravity. Never used in training.
    m.eval(); st=torch.mps.get_rng_state(); ph=sample_phys(1000,dev); pos,_=simulate(*sample_start(1000,dev),ph,CTX+3); c=m.infer(m.encode(render(pos))).cpu(); g=ph[:,:1].cpu(); m.train(); torch.mps.set_rng_state(st)
    X=torch.cat([c,torch.ones(1000,1)],1); w=torch.linalg.lstsq(X[:600],g[:600]).solution; return round((1-((g[600:]-X[600:]@w)**2).sum()/((g[600:]-g[600:].mean())**2).sum()).item(),3)
def main(kind,seed,steps,B=128,dev="mps"):
    torch.manual_seed(seed); m=Model(kind).to(dev); P=[p for n,p in m.named_parameters() if not n.startswith("dec")]
    o=torch.optim.AdamW(P,1e-3,weight_decay=1e-4); od=torch.optim.AdamW(m.dec.parameters(),1e-3); T=CTX+1+ROLL+2; t0=time.time()
    N=60000; ph=sample_phys(N,dev); pos,_=simulate(*sample_start(N,dev),ph,T+8); log=[]
    for i in range(steps):
        lr=1e-3*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*max(0,2*i/steps-1))).item())*.97+.03)
        for g in (*o.param_groups,*od.param_groups): g["lr"]=lr
        j=torch.randint(0,N,(B,),device=dev); s=int(torch.randint(0,9,(1,))); im=render(pos[j,s:s+T]); z=m.encode(im)
        c=m.infer(z[:,:CTX+1]); pz=m.roll(z[:,CTX],c,ROLL); p1=m.step(z[:,:-1].reshape(-1,D),c.repeat_interleave(z.shape[1]-1,0)).view(B,-1,D)
        lp=F.mse_loss(pz,z[:,CTX+1:]); l1=F.mse_loss(p1,z[:,1:]); v,cv=vic(z); _,cc=vic(c); loss=lp+2*l1+2*v+.1*cv+.02*cc
        q=torch.randint(0,B*z.shape[1],(512,),device=dev); tgt=torch.stack([im[:,:-2],im[:,1:-1],im[:,2:]],2).flatten(0,1)[q]; zi=z.reshape(-1,D)[q]; zi=zi if GROUND else zi.detach()
        ld=F.binary_cross_entropy_with_logits(m.decode3(zi+.03*torch.randn_like(zi)),tgt); (loss+GW*ld).backward(); nn.utils.clip_grad_norm_(P,1.); o.step(); od.step(); o.zero_grad(); od.zero_grad()
        if i%500==0 or i==steps-1:
            r=dict(step=i,roll=lp.item(),one=l1.item(),var=v.item(),cov=cv.item(),dec=ld.item(),r2g=monitor(m,dev),sec=round(time.time()-t0,1)); log.append(r); print(r,flush=True)
    torch.save(dict(kind=kind,seed=seed,state=m.state_dict(),log=log),os.environ.get("OUT",f"runs/{kind}_{seed}.pt"))
if __name__=="__main__":
    os.makedirs("runs",exist_ok=True); main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

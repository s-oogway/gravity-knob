import sys,time,json,torch,torch.nn as nn,torch.nn.functional as F
from world import *
D,K,CTX,ROLL=32,4,14,12
def mlp(a,h,b,n=2):
    L=[nn.Linear(a,h),nn.SiLU()]
    for _ in range(n-1): L+=[nn.Linear(h,h),nn.SiLU()]
    return nn.Sequential(*L,nn.Linear(h,b))
class Model(nn.Module):
    def __init__(s,kind):
        super().__init__(); s.kind=kind
        s.enc=nn.Sequential(nn.Conv2d(3,16,4,2,1),nn.SiLU(),nn.Conv2d(16,48,4,2,1),nn.SiLU(),nn.Conv2d(48,64,4,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(1024,256),nn.SiLU(),nn.Linear(256,D))
        s.code=mlp(2*D,256,2*K); s.cn=nn.BatchNorm1d(K,affine=False)
        s.pred=mlp(D+K,512,D,3) if kind=="concat" else mlp(D,512,D if kind=="additive" else D*(K+1),3); s.B=nn.Linear(K,D,bias=False) if kind=="additive" else None
        s.dec=nn.Sequential(nn.Linear(D,256),nn.SiLU(),nn.Linear(256,1024),nn.SiLU(),nn.Unflatten(1,(64,4,4)),nn.ConvTranspose2d(64,48,4,2,1),nn.SiLU(),nn.ConvTranspose2d(48,24,4,2,1),nn.SiLU(),nn.ConvTranspose2d(24,1,4,2,1))
    def encode(s,im):                      # im B,T,S,S -> B,T-2,D ; state t sees frames t..t+2
        x=torch.stack([im[:,:-2],im[:,1:-1],im[:,2:]],2); B,T=x.shape[:2]; return s.enc(x.flatten(0,1)*2-1).view(B,T,D)
    def infer(s,z): v,w=s.code(torch.cat([z[:,:-1],z[:,1:]-z[:,:-1]],-1)).chunk(2,-1); w=w.softmax(1); return s.cn((v*w).sum(1))
    def step(s,z,c):
        if s.kind=="concat": return z+s.pred(torch.cat([z,c],-1))
        if s.kind=="additive": return z+s.pred(z)+s.B(c)
        f=s.pred(z).view(-1,K+1,D); return z+f[:,0]+(c[:,:,None]*f[:,1:]).sum(1)
    def roll(s,z,c,n):
        o=[]
        for _ in range(n): z=s.step(z,c); o.append(z)
        return torch.stack(o,1)
    def decode(s,z): return s.dec(z.reshape(-1,D)).view(*z.shape[:-1],32,32)
def vic(z):
    z=z.reshape(-1,z.shape[-1]); z=z-z.mean(0); v=F.relu(1-(z.var(0)+1e-4).sqrt()).mean(); C=z.T@z/(len(z)-1); return v,(C.fill_diagonal_(0)**2).sum()/z.shape[1]
def main(kind,seed,steps,B=96,dev="mps"):
    torch.manual_seed(seed); m=Model(kind).to(dev); P=[p for n,p in m.named_parameters() if not n.startswith("dec")]
    o=torch.optim.AdamW(P,1e-3,weight_decay=1e-4); od=torch.optim.AdamW(m.dec.parameters(),1e-3); T=CTX+1+ROLL+2; t0=time.time()
    N=60000; ph=sample_phys(N,dev); pos,_=simulate(*sample_start(N,dev),ph,T+8); log=[]
    for i in range(steps):
        lr=1e-3*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*i/steps)).item())*.97+.03)
        for g in (*o.param_groups,*od.param_groups): g["lr"]=lr
        j=torch.randint(0,N,(B,),device=dev); s=int(torch.randint(0,9,(1,))); im=render(pos[j,s:s+T]); z=m.encode(im)
        c=m.infer(z[:,:CTX+1]); pz=m.roll(z[:,CTX],c,ROLL); p1=m.step(z[:,:-1].reshape(-1,D),c.repeat_interleave(z.shape[1]-1,0)).view(B,-1,D)
        lp=F.mse_loss(pz,z[:,CTX+1:]); l1=F.mse_loss(p1,z[:,1:]); v,cv=vic(z); _,cc=vic(c); loss=lp+2*l1+2*v+.1*cv+.02*cc
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(P,1.); o.step()
        q=torch.randint(0,B*z.shape[1],(256,),device=dev); zi=z.detach().reshape(-1,D)[q]; zi=zi+.03*torch.randn_like(zi); ld=F.binary_cross_entropy_with_logits(m.decode(zi),im[:,2:].reshape(-1,32,32)[q]); od.zero_grad(); ld.backward(); od.step()
        if i%250==0 or i==steps-1:
            r=dict(step=i,roll=lp.item(),one=l1.item(),var=v.item(),cov=cv.item(),dec=ld.item(),sec=round(time.time()-t0,1)); log.append(r); print(r,flush=True)
    torch.save(dict(kind=kind,seed=seed,state=m.state_dict(),log=log),f"runs/{kind}_{seed}.pt")
if __name__=="__main__":
    import os; os.makedirs("runs",exist_ok=True); main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

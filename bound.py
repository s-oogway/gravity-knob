"""The best accuracy noisy video allows (Cramer-Rao bound), and a check that it is right.  DEV=cpu python bound.py [clips]
Every pixel gets independent Gaussian noise of size s. Unknown per clip: 2 starting places, 2 starting speeds, gravity, drag, charge = 11 numbers."""
import sys,torch; from twins import *
torch.set_default_dtype(torch.float32); WORLDS=(("inside the range",{}),("charge -0.001",dict(q=-.001)),("gravity -0.005",dict(g=-.005)))
def clips(n,seed,**ch):                              # -> theta (n,11): places, speeds, (g,d,q)
    torch.manual_seed(seed); ph=torch.stack([torch.rand(n)*(b-a)+a for a,b in RANGE.values()],1); p=torch.rand(n,4)*(1-2*R)+R; v=(torch.rand(n,4)*2-1)*.06
    for a,x in ch.items(): ph[:,NAMES.index(a)]=x
    return torch.cat([p,v,ph],1).double()
def path(th): return fly2(th[:,:4].view(-1,2,2),th[:,4:8].view(-1,2,2),th[:,8:],T)[0]
def film(th): return both(path(th)).flatten(1)       # every pixel of every frame, no noise
def slopes(f,th):                                    # how each output moves with each unknown, exactly (forward differentiation)
    J=[]
    for k in range(th.shape[1]): e=torch.zeros_like(th); e[:,k]=1; y,d=torch.func.jvp(f,(th,),(e,)); J.append(d)
    return y,torch.stack(J,2)
SCALE=torch.tensor([.1]*4+[.01]*4+[.001,.01,.001],dtype=torch.double)       # only to keep the sums well conditioned
def info(f,th): y,J=slopes(f,th); J=J*SCALE; return y,J,J.transpose(1,2)@J
def bound(th):                                       # smallest possible standard deviation of (g,d,q) per clip, for noise of size 1
    return torch.cat([(torch.linalg.inv(info(film,q)[2]).diagonal(dim1=1,dim2=2).sqrt()*SCALE)[:,8:] for q in th.split(50)])
def ruler(th,s,seed,iters=6):                       # least squares on the noisy pixels with the TRUE simulator, started at the truth
    out=[]
    for i,t in enumerate(th.split(50)):
        torch.manual_seed(seed+i); x=film(t); x=x+s*torch.randn_like(x); q=t.clone(); lam=torch.full((len(q),),1e-4).double(); y,J,H=info(film,q); cost=((x-y)**2).sum(1)
        for _ in range(iters):
            g=(J.transpose(1,2)@(x-y)[...,None]); D=torch.diag_embed(H.diagonal(dim1=1,dim2=2)); st=torch.linalg.solve(H+lam[:,None,None]*D,g)[...,0]*SCALE; n=q+st; yn,Jn,Hn=info(film,n); c=((x-yn)**2).sum(1); ok=c<cost
            q=torch.where(ok[:,None],n,q); y=torch.where(ok[:,None],yn,y); J=torch.where(ok[:,None,None],Jn,J); H=torch.where(ok[:,None,None],Hn,H); cost=torch.where(ok,c,cost); lam=torch.where(ok,lam*.1,lam*10)
        out.append(q[:,8:])
    return torch.cat(out)
rms=lambda x: (x**2).mean(0).sqrt()
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 500; fmt=lambda v: " ".join(f"{a:.2e}" for a in v.tolist()); t=time.time()
    th=clips(20,1); E=torch.diag(SCALE*1e-6); a=slopes(film,th)[1]*SCALE; b=torch.stack([(film(th+E[k])-film(th-E[k]))/2e-6 for k in range(11)],2); print(f"slopes against small steps: largest gap {(a-b).abs().max():.1e} of {a.abs().max():.1e}")
    for name,ch in WORLDS:
        th=clips(n,20_000_001,**ch); cr=bound(th); print(f"\n{name}: {n} clips. columns: gravity drag charge")
        for s in (.05,.2,.4):
            e=ruler(th,s,5)-th[:,8:]; z=e/(s*cr); print(f"  noise {s}: bound {fmt(rms(s*cr))} | ruler error {fmt(rms(e))} | ratio {' '.join(f'{x:.2f}' for x in (rms(e)/rms(s*cr)).tolist())} | spread of error/bound, clip by clip {' '.join(f'{x:.2f}' for x in z.std(0).tolist())} | {time.time()-t:.0f}s",flush=True)

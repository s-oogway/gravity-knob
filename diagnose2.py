"""Where is the strength of gravity lost? State -> code -> one step -> roll-out, each as a slope against the true value (1 = full strength)."""
import sys; from evaluate2 import *
f=sys.argv[1]; m,k=load(f); torch.manual_seed(3); N=3000; ph=sample_phys(N,dev); pos,hit=simulate(*sample_start(N,dev),ph,CTX+3); g=ph[:,0].cpu()
sl=lambda x,y: (((x-x.mean())*(y-y.mean())).sum()/((x-x.mean())**2).sum()).item()
with torch.no_grad():
    z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); h=hit[:,1:-2]|hit[:,2:-1]|hit[:,3:]; f0,F_=m.parts(z[:,:-1]); d=z[:,1:]-z[:,:-1]; free=~h
    # true effect of g on the state, per unit g: regress free-flight change of state on g
    gg=ph[:,:1].expand(-1,h.shape[1])[free].cpu(); true=torch.tensor([sl(gg,d[...,i][free].cpu()) for i in range(D)]); print("true push on the state per unit g      ",[round(v,2) for v in true.tolist()])
    print("default guess F0, free flight, per g   ",[round(sl(gg,f0[...,i][free].cpu()),2) for i in range(D)])
    u=(true/true.norm()**2).to(dev)
    print("learned push directions B, sizes       ",[round(v,4) for v in F_[0,0].norm(dim=-1).tolist()]," ridge matters when size^2 is near 1e-6")
    for n,c in (("model's own code",m.infer(z)),("free flight only, no ridge",torch.linalg.lstsq(torch.cat([F_[0,0].T.cpu()]),((d-f0)*free[...,None]).sum(1).cpu().T/free.sum(1).cpu().clamp_min(1)).solution.T.to(dev))):
        push=((c[:,None,:,None]*F_).sum(-2)[:,0]@u).cpu(); ok=free.sum(1).cpu()>3; print(f"push implied by {n}: strength {sl(g[ok],push[ok]):.2f}  R2 with g {torch.corrcoef(torch.stack([g[ok],push[ok]]))[0,1].item()**2:.2f}")
    c=m.infer(z); e=(d-f0-(c[:,None,:,None]*F_).sum(-2)); print("free-flight error per state number     ",[round(v,3) for v in e[free].abs().median(0).values.tolist()]," gravity's typical size",round((true.norm()*g.std()).item(),3))
    dv=(f0@u)[free].cpu(); zf=z[:,:-1][free].cpu(); X=torch.cat([zf,torch.ones(len(zf),1)],1); print("default push depends on state (x,y,vx,vy)",[round(v,4) for v in torch.linalg.lstsq(X,dv[:,None]).solution[:4,0].tolist()])
    X2=torch.cat([zf,torch.ones(len(zf),1)],1); print("true change depends on state             ",[round(v,4) for v in torch.linalg.lstsq(X2,(d@u)[free].cpu()[:,None]).solution[:4,0].tolist()])

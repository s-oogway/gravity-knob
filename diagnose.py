"""Where does the gravity signal go? Checks the eye, then refits the code with and without wall-hit moments."""
import sys; from evaluate2 import *
for f in sys.argv[1:]:
    m,k=load(f); torch.manual_seed(3); ph=sample_phys(3000,dev); pos,hit=simulate(*sample_start(3000,dev),ph,CTX+3)
    with torch.no_grad():
        K_=torch.cat([m.look(render(q)) for q in pos.split(200)]); z=m.state(K_); x=K_.flatten(0,1).cpu(); y=pos.flatten(0,1).cpu(); p=torch.cat([x,torch.ones(len(x),1)],1)@lin(x,y)
        print(f,"| position from one look, straight-line fit: R2",[round(v,5) for v in r2(y,p).tolist()],"typical error",round((p-y).norm(dim=1).median().item(),5))
        v=(z[:,1:]-z[:,:-1]); f0,F_=m.parts(z[:,:-1]); r=(v-f0).norm(dim=-1); h=hit[:,1:-2]|hit[:,2:-1]|hit[:,3:]
        print("  typical surprise: free flight",round(r[~h].median().item(),4)," near a wall hit",round(r[h].median().item(),4)," share of moments near a hit",round(h.float().mean().item(),2))
        def fit(w):
            A=torch.einsum("bt,btkd,btjd->bkj",w,F_,F_)+1e-5*torch.eye(m.K,device=dev); return torch.linalg.solve(A.cpu(),torch.einsum("bt,btkd,btd->bk",w,F_,v-f0).cpu())
        for n,w in (("all moments",torch.ones_like(r)),("free flight only",(~h).float())):
            c=fit(w); X=torch.cat([c,torch.ones(3000,1)],1); g=ph.cpu(); W=torch.linalg.lstsq(X[:2000],g[:2000]).solution; print("  gravity readable from code,",n,": R2",round(r2(g[2000:],X[2000:]@W)[0].item(),3))
        zz=torch.cat([z[:,1:]-z[:,:-1],z[:,:-1]],-1); mm=(~h)[...,None].float(); q=(zz*mm).sum(1)/mm.sum(1).clamp_min(1); q=torch.cat([q,torch.ones(3000,1,device=dev)],1).cpu(); W=torch.linalg.lstsq(q[:2000],g[:2000]).solution; print("  ceiling: average free-flight change of state -> g R2",round(r2(g[2000:],q[2000:]@W)[0].item(),3))

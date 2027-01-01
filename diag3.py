from openair import *; from evaluate3 import load,lin,one
def r2(f,t): return (1-((t-one(f)@lin(f,t))**2).sum(0)/((t-t.mean(0))**2).sum(0)).tolist()
with torch.no_grad():
  for n in ("push_solve","solve"):
    m,_=load(f"runs3/{n}_0.pt"); pos,vs,ph=throws(4000,5); z=torch.cat([m.encode(render(q)) for q in pos.split(200)]); c=m.infer(z).cpu(); g=ph.cpu()
    f0,F_=m.parts(z[:,:-1]); res=(z[:,1:]-z[:,:-1]-f0).mean(1).cpu(); print(n,"R2 g from c",r2(c,g)[0],"from mean residual",r2(res,g)[0],"c std",c.std(0).tolist(),"z std",z.flatten(0,1).std(0).tolist())
    mv=z.mean(1).cpu(); print("  c from g,d",r2(g,c)," c from mean state",r2(mv,c)," both",r2(torch.cat([g,mv],1),c)," R2 g from c + mean state",r2(torch.cat([c,mv],1),g)[0])
    if m.B is not None: print("  B",(m.B*.1).cpu())
    # which push would be right: true extra push per unit g
    A=lin(torch.cat([g,mv],1),(z[:,1:]-z[:,:-1]).mean(1).cpu()); print("  state change per step for g=.004:",(A[0]*.004).tolist())
    err=(m.step(z[:,:-1],c.to(dev)[:,None].expand(-1,z.shape[1]-1,-1))-z[:,1:]); print("  one-step rms per dim",err.pow(2).mean((0,1)).sqrt().tolist())

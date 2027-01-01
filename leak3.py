# how well does the state line up with true position, and where does g show? (diagnosis only)
from openair import *; from evaluate3 import load,lin,one
m,_=load("runs3/solve_0.pt")
with torch.no_grad():
    pos,vs,ph=throws(4000,5); z=torch.cat([m.encode(render(q)) for q in pos.split(200)])
    x=pos[:,2:].reshape(-1,2).cpu(); y=z[...,:2].reshape(-1,2).cpu(); W=lin(y,x); e=(one(y)@W-x); print("position from state, linear: rms",e.pow(2).mean().sqrt().item(),"of spread",x.std().item())
    dz=z[:,1:,2:]-z[:,:-1,2:]; f=dz.mean(1).cpu(); t=ph.cpu(); print("R2 g from mean change in speed", (1-((t-one(f)@lin(f,t))**2).sum(0)/((t-t.mean(0))**2).sum(0)).tolist())
    f=torch.cat([dz.mean(1),(dz*z[:,:-1,2:]).mean(1),z[:,:-1,2:].mean(1)],1).cpu(); print("with speeds", (1-((t-one(f)@lin(f,t))**2).sum(0)/((t-t.mean(0))**2).sum(0)).tolist())

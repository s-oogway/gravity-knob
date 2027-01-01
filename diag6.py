# turn gravity to -0.005 and follow the change in speed and place, step by step: model against simulator. One ball, free flight.
from evaluate5 import *
@torch.no_grad()
def go(f,P,V,H):
    m,k=load(f); _,_,pa,_,ca=watch(m,4000,10**6); ca,pa=ca.cpu(),pa.cpu(); sd=pa.std(0); A=(lin((pa-pa.mean(0))/sd,ca)[:2]/sd[:,None]).to(dev); read=lin(ca,pa)
    z=torch.cat([m.encode(render(q)) for q in P.split(200)]); c=m.infer(z); est=(one(c.cpu())@read).to(dev)
    enc=lambda hist: m.encode(render(hist))
    def true(g): q=H.clone(); q[:,0]=g if g is not None else H[:,0]; x=fly(P[:,-1],V[:,-1],q,8)[0][:,1:]; return m.state(m.look(render(torch.cat([P[:,-2:],x],1)))),x
    d=(-.005-est[:,0])[:,None]; t1,x1=true(-.005); t0,x0=true(None); w1=m.roll(z[:,-1],c+d*A[0],7); w0=m.roll(z[:,-1],c,7); dt=t1-t0; dw=w1-w0; u=dt[:,-1].mean(0); pv=u[2:]/u[2:].norm(); pp=u[:2]/u[:2].norm()
    print(f"\n{f}  g read: bias {(est[:,0]-H[:,0]).mean():+.5f}, rms {(est[:,0]-H[:,0]).pow(2).mean().sqrt():.5f}"); print("  frame                 "+"   ".join(f"{i+1:5d}" for i in range(7)))
    for n,a,b in (("change in speed",(dw[...,2:]@pv),(dt[...,2:]@pv)),("change in place",(dw[...,:2]@pp),(dt[...,:2]@pp))): print(f"  {n}, model/true "+"   ".join(f"{(a[:,i].median()/b[:,i].median()).item():5.2f}" for i in range(7)))
    y1=centre(torch.sigmoid(m.decode(w1)))[...,1]; y0=centre(torch.sigmoid(m.decode(w0)))[...,1]; print("  change in drawn place "+"   ".join(f"{((y1-y0)[:,i].median()/(x1-x0)[:,i,1].median()).item():5.2f}" for i in range(7)))
    print("  pull: turned %.5f true %.5f | untouched %.5f true %.5f"%tuple(accel(x[:,:6].cpu()).median().item() for x in (y1,x1[...,1],y0,x0[...,1])))
(_,(P,V,H))=cache()
for f in sys.argv[1:]: go(f,P,V,H)

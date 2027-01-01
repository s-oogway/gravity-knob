"""Open-air world model: a ball thrown through space with hidden gravity and drag. No walls.
python openair.py seed steps kind [kind ...]"""
import sys,os,time,torch,torch.nn as nn,torch.nn.functional as F
import world,world2
from world2 import Eye,World,mlp,dev
R=.09; SUB=8; T=18; TRAIN=dict(g=(.001,.005),d=(0.,.04)); VMAX=.06; PEN=float(os.environ.get("PEN",1)); SLOT=float(os.environ.get("SLOT",1)); CALM=float(os.environ.get("CALM",1))
world.R=R; world2.R=R                      # eye training, drawing and rendering all read this radius
render=world.render; centre=world.centre
def fly(p,v,ph,n):                         # exact path and final speed, no walls. y points down
    h=1/SUB; out=[p]; vs=[v]
    for _ in range(n-1):
        for _ in range(SUB):
            v=v*(1-ph[:,1:2]*h); v=torch.stack([v[:,0],v[:,1]+ph[:,0]*h],1); p=p+v*h
        out.append(p); vs.append(v)
    return torch.stack(out,1),torch.stack(vs,1)
def inside(pos): return ((pos>R)&(pos<1-R)).all(-1)
def throws(n,seed,frames=T):               # random throws that stay in view
    torch.manual_seed(seed); P=[];PH=[];V=[]; c=0
    while c<n:
        m=100000; ph=torch.stack([torch.rand(m,device=dev)*(b-a)+a for a,b in TRAIN.values()],1); p=torch.rand(m,2,device=dev)*(1-2*R)+R; v=(torch.rand(m,2,device=dev)*2-1)*VMAX
        pos,vs=fly(p,v,ph,frames); ok=inside(pos).all(1); P.append(pos[ok]);PH.append(ph[ok]);V.append(vs[ok]); c+=int(ok.sum())
    return torch.cat(P)[:n],torch.cat(V)[:n],torch.cat(PH)[:n]
def train(m,z,seed,steps,ph,B=1024,n=12):
    torch.manual_seed(seed+1000); P=[*m.pred.parameters()]+([*m.code.parameters()] if m.code else [])+([m.B] if m.B is not None else [])+([m.S] if m.S is not None else []); o=torch.optim.AdamW(P,2e-3,weight_decay=1e-5); t=time.time(); m.log=[]
    for i in range(steps):
        for g in o.param_groups: g["lr"]=2e-3*min(1,i/200)*(.5*(1+torch.cos(torch.tensor(3.14159*i/steps)).item()))+1e-5
        q=z[torch.randint(0,len(z),(B,),device=dev)]; c=m.infer(q); l=F.smooth_l1_loss(m.step(q[:,:-1],c[:,None].expand(-1,q.shape[1]-1,-1)),q[:,1:],beta=.02)
        if PEN and m.kind=="concat_pen": x=q[:,:-1]; cc=c[:,None].expand(-1,x.shape[1],-1); l=l+PEN*(.1*(m.pred(torch.cat([x,cc],-1))-m.pred(torch.cat([x,cc*0],-1)))).pow(2).mean()   # same penalty for the ordinary design
        if PEN and not m.kind.startswith("concat"): f0,f=m.parts(q[:,:-1]); l=l+(SLOT*(c[:,None,:3,None]*f[...,:3,:]).sum(-2).pow(2).mean() if m.S is not None else PEN*(c[:,None,:,None]*f).sum(-2).pow(2).mean())   # smallest push that explains the clip: removes the free trade between F0 and the knob
        if m.kind.startswith("calm"):          # the push one clip's code would give at other clips' states should stay the same unless it has to change
            _,f=m.parts(q[:,:-1]); pool=f.flatten(0,1); other=pool[torch.randint(0,len(pool),(len(q),16),device=dev)]; l=l+CALM*(c[:,None,:,None]*other).sum(-2).var(1).mean()
        if m.kind=="concat_calm":              # the same rule for the ordinary design
            x=q[:,:-1].reshape(-1,q.shape[-1]); far=x[torch.randint(0,len(x),(len(q),16),device=dev)]; cc=c[:,None].expand(-1,16,-1); l=l+CALM*(.1*(m.pred(torch.cat([far,cc],-1))-m.pred(torch.cat([far,cc*0],-1)))).var(1).mean()
        if i>=.7*steps: l=l+.3*F.smooth_l1_loss(m.roll(q[:,0],c,n),q[:,1:n+1],beta=.02)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(P,1.); o.step()
        if i%500==0 or i==steps-1:
            with torch.no_grad(): c=m.infer(z[:2000]).cpu()
            X=torch.cat([c,torch.ones(2000,1)],1); y=ph[:2000].cpu(); w=torch.linalg.lstsq(X[:1200],y[:1200],driver="gelsd").solution; r2=(1-((y[1200:]-X[1200:]@w)**2).sum(0)/((y[1200:]-y[1200:].mean(0))**2).sum(0)).tolist()
            m.log.append(dict(step=i,loss=l.item(),r2=r2)); print(f"{m.kind} s{seed} {i} loss {l.item():.5f} R2 g {r2[0]:.3f} drag {r2[1]:.3f} {time.time()-t:.0f}s",flush=True)
    return m.eval()
if __name__=="__main__":
    seed,steps=int(sys.argv[1]),int(sys.argv[2]); os.makedirs("runs3",exist_ok=True); ep=f"runs3/eye_{seed}.pt"
    if os.path.exists(ep): eye=Eye("places").to(dev); eye.load_state_dict(torch.load(ep,map_location=dev)); eye.eval().requires_grad_(False)
    else: eye=world2.train_eye("places",seed,2500); torch.save(eye.state_dict(),ep)
    pos,_,ph=throws(40000,seed+50); base=World("solve",eye).to(dev); k=torch.cat([base.look(render(q)) for q in pos.split(128)]); base.fit_state(k[:10000])
    for kind in sys.argv[3:]:
        torch.manual_seed(seed); m=World(kind,eye).to(dev); m.mu.copy_(base.mu); m.P.copy_(base.P); m.pic.load_state_dict(base.pic.state_dict()); train(m,torch.cat([m.state(q) for q in k.split(5000)]).detach(),seed,steps,ph)
        torch.save(dict(kind=kind,K=m.K,seed=seed,state=m.state_dict(),log=m.log,spec=base.spec),f"runs3/{kind}_{seed}.pt")

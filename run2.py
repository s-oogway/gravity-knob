"""python run2.py seed steps eye kind [kind ...]"""
import os; from world2 import *
seed,steps,ek=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; os.makedirs("runs2",exist_ok=True); ep=f"runs2/eye_{ek}_{seed}.pt"
if os.path.exists(ep): eye=Eye(ek).to(dev); eye.load_state_dict(torch.load(ep,map_location=dev)); eye.eval().requires_grad_(False)
else: eye=train_eye(ek,seed); torch.save(eye.state_dict(),ep)
w=World("solve",eye).to(dev); t=time.time(); k,ph=data(w,40000,seed+50); print(f"looked at {k.shape[0]*k.shape[1]} frames in {time.time()-t:.0f}s",flush=True)
for kind in sys.argv[4:]:
    torch.manual_seed(seed); m=World(kind,eye).to(dev); m.fit_state(k[:5000]); train_world(m,k,seed,steps,B=1024,ph=ph); print(kind,"state spectrum",[f"{v:.1e}" for v in m.spec],flush=True)
    torch.save(dict(kind=kind,eye=ek,K=m.K,seed=seed,state=m.state_dict(),log=m.log),f"runs2/{ek}_{kind}_{seed}.pt")

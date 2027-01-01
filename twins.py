"""Two balls that look the same, in one grey picture. python twins.py seed steps kind [kind ...]  Writes runs6/. No labels are used to find, follow or model the balls."""
from twoballs import *; import twoballs as TB
def both(pos): return torch.maximum(render(pos[...,0,:]),render(pos[...,1,:]))        # (...,2 balls,2) -> one picture, brighter ball wins
class Pair(nn.Module):                               # one picture -> two places, in no order. It names the midpoint and the gap with its angle doubled, so swapping the balls changes nothing.
    def __init__(s):
        super().__init__(); s.f=nn.Sequential(nn.Conv2d(1,32,5,2,2),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.SiLU(),nn.Conv2d(64,64,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(1024,256),nn.SiLU(),nn.Linear(256,4))
    def forward(s,im):
        m,a,b=(o:=s.f(im[:,None]*2-1))[:,:2],o[:,2],o[:,3]; r=(a*a+b*b+1e-4).sqrt(); gx=((r+a).clamp_min(0)/2+1e-6).sqrt(); gy=((r-a).clamp_min(0)/2+1e-6).sqrt()*torch.where(b<0,-1.,1.); g=torch.stack([gx,gy],1)
        return torch.stack([m+g,m-g],1)               # (N,2,2)
def sharpen(w,seed,steps=16000):                     # the two-ball eye reads places by redrawing, so the single-ball drawer must be exact. Single-ball pictures only.
    torch.manual_seed(seed+2000); n=w.eye.n; w.pic.requires_grad_(True); o=torch.optim.AdamW(w.pic.parameters(),1e-3,weight_decay=0)
    for i in range(steps):
        for g in o.param_groups: g["lr"]=1e-3*min(1,i/100)*(1-i/steps)+1e-6
        im=render(torch.rand(1024,2,device=dev)*(1-2*R)+R); q=((w.eye.see(im)-w.mu[:n])@w.P[2*n:,:2]).detach(); l=(torch.sigmoid(w.pic(q))-im.flatten(1)).pow(2).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
    w.pic.requires_grad_(False); print(f"drawer sharpened, squared picture error {l.item():.4f}",flush=True)
def drawn(pic,y): return torch.maximum(pic(y[:,0]),pic(y[:,1]))
def train_pair(pic,seed,steps=6000,B=512):
    torch.manual_seed(seed+3000); m=Pair().to(dev); o=torch.optim.AdamW(m.parameters(),1e-3); pos=throws2(20000,seed+70)[0].flatten(0,1); t=time.time()
    for i in range(steps):
        for g in o.param_groups: g["lr"]=1e-3*min(1,i/200)*(1-i/steps)+1e-5
        im=both(pos[torch.randint(0,len(pos),(B,),device=dev)]); l=F.binary_cross_entropy_with_logits(drawn(pic,m(im)),im.flatten(1)); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); o.step()
        if i%2000==0 or i==steps-1: print(f"pair {i} picture loss {l.item():.4f} {time.time()-t:.0f}s",flush=True)
    return m.eval().requires_grad_(False)
@torch.no_grad()
def refine(pic,im,y,iters=8):                        # damped least squares: move the two places until the redrawn picture matches
    x=im.flatten(1); n=len(y); lam=torch.full((n,),1e-2,device=y.device); f=lambda q: torch.sigmoid(pic(q)); e=torch.eye(2,device=y.device)
    def res(y): return (torch.sigmoid(drawn(pic,y))-x).pow(2).sum(1)
    cur=res(y)
    for _ in range(iters):
        J=[]; v=[]
        for b in (0,1):
            for k in (0,1): p,d=torch.func.jvp(f,(y[:,b],),(e[k].expand(n,2),)); J.append(d)
            v.append(p)
        top=(v[0]>=v[1]).float(); J=torch.stack([J[0]*top,J[1]*top,J[2]*(1-top),J[3]*(1-top)],2); r=torch.maximum(*v)-x
        H=J.transpose(1,2)@J; H=H+(lam[:,None]*(H.diagonal(dim1=1,dim2=2)+1e-2))[:,:,None]*torch.eye(4,device=y.device); g=(J.transpose(1,2)@r[:,:,None]); M=torch.cat([H,g],2)
        for i in range(4): q=M[:,i:i+1]/M[:,i:i+1,i:i+1]; c=M[:,:,i:i+1].clone(); c[:,i]=0; M=M-c*q; M=torch.cat([M[:,:i],q,M[:,i+1:]],1)
        new=y-M[:,:,4].view(n,2,2).clamp(-.5,.5); k=res(new); ok=k<cur; y=torch.where(ok[:,None,None],new,y); cur=torch.where(ok,k,cur); lam=torch.where(ok,lam*.3,lam*5).clamp(1e-5,1e3)
    return y,cur
@torch.no_grad()
def follow(y):                                       # (N,T,2,2) in any order -> each ball keeps its slot: the order over the whole clip with the smallest total change of speed
    N,T_=y.shape[:2]; Y=torch.stack([y,y.flip(2)],2); best=torch.zeros(N,2,2,device=y.device); best[:,1]=1e9; back=[]           # best[:,order at t-1,order at t]; first order fixed
    for t in range(2,T_):
        c=(Y[:,t,None,None,:]-2*Y[:,t-1,None,:,None]+Y[:,t-2,:,None,None]).pow(2).sum((-1,-2)); tot=best[...,None]+c; best,i=tot.min(1); back.append(i)
    k=best.flatten(1).argmin(1); a,b=k//2,k%2; o=[b,a]; j=torch.arange(N,device=y.device)
    for i in reversed(back): o.append(i[j,o[-1],o[-2]])
    o=torch.stack(o[::-1],1); return torch.gather(Y,2,o[:,:,None,None,None].expand(-1,-1,1,2,2))[:,:,0]
@torch.no_grad()
def greedy(y,line):                                  # frame by frame: match to the last place (line=0) or to where a straight line would put it (line=1)
    o=[y[:,0]]
    for t in range(1,y.shape[1]): g=o[-1]+(o[-1]-o[-2] if line and t>1 else 0); a=y[:,t]; b=a.flip(1); k=(b-g).pow(2).sum((1,2))<(a-g).pow(2).sum((1,2)); o.append(torch.where(k[:,None,None],b,a))
    return torch.stack(o,1)
def keep(y): h=os.environ.get("FOLLOW","whole"); return y if os.environ.get("NOFOLLOW") else follow(y) if h=="whole" else greedy(y,h=="line")
class Twin(Two):
    def __init__(s,kind,one,K=4): super().__init__(kind,one,K); s.pair=Pair(); s.align=False; (setattr(s.old,"pair",None) if s.old is not None else None)
    def spot(s,im): y=torch.cat([refine(s.one.pic,q,s.pair(q))[0] for q in im.flatten(0,1).split(8192)]); return y.view(*im.shape[:2],2,2)
    def to_state(s,y): v=s.one.P[-s.one.eye.n:]; scale=(v[:,2:].norm(dim=0)/v[:,:2].norm(dim=0)); return torch.cat([torch.cat([y[:,2:,b],(y[:,2:,b]-y[:,1:-1,b])*scale],-1) for b in (0,1)],-1)
    def see(s,pos):
        z=torch.cat([s.to_state(keep(s.spot(both(q)))) for q in pos.split(2000)])
        if s.align:                                  # scoring only: call the balls by the same names as the simulator, from the last frame
            w=s.where(z[:,-1:])[:,0]; p=pos[:,-1]; swap=(w.flip(1)-p).norm(dim=-1).sum(1)<(w-p).norm(dim=-1).sum(1); z=torch.where(swap[:,None,None],torch.cat([z[...,4:],z[...,:4]],-1),z)
        return z
def load_twin(f): k=torch.load(f,map_location=dev); m=Twin(k["kind"],World("solve",Eye("places")),k["K"]).to(dev); m.load_state_dict(k["state"]); m.align=True; return m.eval(),k
@torch.no_grad()
def check(m,n=2000,seed=777):                        # how good are the eyes? uses true places, for reporting only
    pos,_,_=throws2(n,seed); y=m.spot(both(pos)); z=m.to_state(follow(y)); w=m.where(z); p=pos[:,2:]; d=lambda a,b:(a-b).norm(dim=-1); same=d(w,p).sum(-1); other=d(w.flip(2),p).sum(-1); o=(other<same); mix=(o!=o[:,-1:]).any(1).float().mean().item(); e=torch.where(o[...,None],d(w.flip(2),p),d(w,p)); gap=d(p[:,:,0],p[:,:,1]); raw=m.where(m.to_state(y)); oo=d(raw.flip(2),p).sum(-1)<d(raw,p).sum(-1)
    print(f"  places: error median {e.median().item():.4f}, 99th {e.flatten().kthvalue(int(.99*e.numel()))[0].item():.4f} of frame width; by true gap "+" ".join(f"[{a},{b}) {e[(gap>=a)&(gap<b)].mean().item():.4f} ({((gap>=a)&(gap<b)).float().mean().item():.1%})" for a,b in ((0,.05),(.05,.1),(.1,.2),(.2,2)))+f"; clips with balls mixed up {mix:.1%} (without following {(oo!=oo[:,-1:]).any(1).float().mean().item():.1%})",flush=True); return mix
if __name__=="__main__":
    seed,steps=int(sys.argv[1]),int(sys.argv[2]); out=os.environ.get("OUT","runs6"); os.makedirs(out,exist_ok=True); w=single(seed); p=f"runs6/pair_{seed}.pt"; os.makedirs("runs6",exist_ok=True); pair=Pair().to(dev)
    if os.path.exists(p): k=torch.load(p,map_location=dev); pair.load_state_dict(k["pair"]); w.pic.load_state_dict(k["pic"])
    else: sharpen(w,seed); pair=train_pair(w.pic,seed); torch.save(dict(pair=pair.state_dict(),pic=w.pic.state_dict()),p)
    m=Twin("solve",w).to(dev); m.pair.load_state_dict(pair.state_dict()); m.requires_grad_(False); check(m); t=time.time()
    if len(sys.argv)>3: pos,_,ph=throws2(40000,seed+50); z=m.see(pos); print(f"  40,000 clips read in {time.time()-t:.0f}s",flush=True)
    for kind in sys.argv[3:]:
        torch.manual_seed(seed); m=Twin(kind,w).to(dev); m.pair.load_state_dict(pair.state_dict()); m.pair.requires_grad_(False)
        if kind=="grow": old=torch.load(f"{os.environ.get('FROM','runs6')}/solve_{seed}.pt",map_location=dev)["state"]; m.load_state_dict({**m.state_dict(),**old,"S":m.S.data*.3,"cm":m.cm,"cs":m.cs}); train2(m,z,seed,steps,ph,lr=1e-3,ramp=steps//2,late=0)
        else:
            if m.given: m.cm.copy_(ph.mean(0)); m.cs.copy_(ph.std(0))
            train2(m,z,seed,steps,ph)
        torch.save(dict(kind=kind,K=m.K,seed=seed,state=m.state_dict(),log=m.log),f"{out}/{kind}_{seed}.pt")

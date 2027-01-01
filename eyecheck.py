"""How well does each frozen eye know where the ball is? Linear and two-number readout of position from one picture. python eyecheck.py seed ..."""
from twoballs import *
@torch.no_grad()
def go(s):
    e=Eye("places").to(dev); e.load_state_dict(torch.load(f"runs3/eye_{s}.pt",map_location=dev)); e.eval(); torch.manual_seed(99); p=torch.rand(4000,2,device=dev)*(1-2*R)+R; k=e.see(render(p)).cpu(); p=p.cpu()
    r2=lambda X:(1-((p[2000:]-torch.cat([X[2000:],torch.ones(2000,1)],1)@torch.linalg.lstsq(torch.cat([X[:2000],torch.ones(2000,1)],1),p[:2000],driver="gelsd").solution)**2).sum(0)/((p[2000:]-p[2000:].mean(0))**2).sum(0)).tolist()
    u,v=torch.linalg.eigh(torch.cov(k.T)); u=u.flip(0); print(f"eye {s}: position R2 from all its numbers x {r2(k)[0]:.3f} y {r2(k)[1]:.3f} | from the top 2 directions x {r2(k@v.flip(1)[:,:2])[0]:.3f} y {r2(k@v.flip(1)[:,:2])[1]:.3f} | variance share of top 4 directions {[round(x,3) for x in (u/u.sum())[:4].tolist()]}",flush=True)
for s in sys.argv[1:]: go(int(s))

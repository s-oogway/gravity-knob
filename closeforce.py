# attract force test for pairs that are already close
from evaluate6 import *; import evaluate6 as E
def close():
    P,V,H=throws2(400000,TEST+5); s=(P[:,-1,0]-P[:,-1,1]).norm(dim=-1); ok=free(P[:,-1]).all(1)&(s<.15)&(s>.03)
    for i,v in ((2,-.001),(0,-.005)): q=H.clone(); q[:,i]=v; ok&=free(fly2(P[:,-1],V[:,-1],q,5)[0]).flatten(1).all(1)
    return P[ok][:500],V[ok][:500],H[ok][:500]
with torch.no_grad(): E.POOL=close()
for f in sys.argv[1:]: r=E.go(f,200)["attract"]; print(f"{f}: gap 0.03 to 0.15, n={r['n']}: slope {r['slope']:.2f}, correlation {r['corr']:.2f}, median {r['med']:+.4f} true {r['med_true']:+.4f}, right sign {r['right_sign']:.0%}",flush=True)

"""Which settings of each rival go on? python choose.py 3 seed ...  prints kind:a+b+c, the best few for measuring attraction plus the best few for imagining it, averaged over the practice seeds given (only settings run on all of them)."""
import json,sys; n=int(sys.argv[1]); R=[json.load(open(f"runs7/tune_{s}.json")) for s in sys.argv[2:]]; out=[]
Q=dict(measure=lambda r: r["attract"]["rmse"][2],imagine=lambda r: r["attract"].get("imagine"))
for k in ("ordinary","switchboard","memory","told"):
    tags=[t for t in R[0] if t.startswith(k+":") and all(t in r for r in R)]; pick=[]
    for q,f in Q.items():
        if f(R[0][tags[0]]) is None: continue
        v=sorted((sum(f(r[t]) for r in R)/len(R),t) for t in tags); pick+=[t for _,t in v[:n]]; print(k,q," ".join(f"{t.split(':')[1]}={x:.3g}" for x,t in v),file=sys.stderr)
    out.append(k+":"+"+".join(sorted({t.split(":")[1] for t in pick},key=int)))
print(" ".join(out))

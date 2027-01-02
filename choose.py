"""Which settings of each rival go on? python choose.py 3 seed ...   prints kind:a+b+c: the best few for each question, averaged over the practice seeds given.
Questions: measure attraction, imagine attraction, and for 'told' also charge INSIDE the training range (used for R3 only). PICKS=file also writes the single best per question."""
import json,os,sys; n=int(sys.argv[1]); D=os.environ.get("RIVALS","runs7"); R=[json.load(open(f"{D}/tune_{s}.json")) for s in sys.argv[2:]]; out=[]; best={}
Q=dict(measure=lambda r: r["attract"]["rmse"][2],imagine=lambda r: r["attract"].get("imagine"),inside=lambda r: r["inside"]["rmse"][2])
for k in ("ordinary","switchboard","memory","told"):
    tags=[t for t in R[0] if t.startswith(k+":") and all(t in r for r in R)]; pick=[]; left=sorted({t for r in R for t in r if t.startswith(k+":")}-set(tags))
    if left: print("not run on every seed, so not considered:"," ".join(left),file=sys.stderr)
    for q,f in Q.items():
        if f(R[0][tags[0]]) is None or q=="inside" and k!="told": continue
        v=sorted((sum(f(r[t]) for r in R)/len(R),t) for t in tags); pick+=[t for _,t in v[:n]]; best.setdefault(k,{})[q]=int(v[0][1].split(":")[1]); print(k,q," ".join(f"{t.split(':')[1]}={x:.3g}" for x,t in v),file=sys.stderr)
    out.append(k+":"+"+".join(sorted({t.split(":")[1] for t in pick},key=int)))
if os.environ.get("PICKS"): json.dump(best,open(os.environ["PICKS"],"w"),indent=1)
print(" ".join(out))

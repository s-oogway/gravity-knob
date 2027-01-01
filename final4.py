"""Table for the soft box. python final4.py results/soft_fresh_seeds.json"""
import json,sys; R=[r for f in sys.argv[1:] for r in json.load(open(f))]; g=lambda r,v:[x for x in r["rows"] if abs(x["g"]-v)<1e-9][0]; L=lambda v,n: " ".join(f"{x:.{n}f}" for x in v)
print("One number per seed. pull/true: median free-flight acceleration over 6 imagined frames. e20: mean position error over 20 frames (share of frame width).")
print(f"{'model':18s}| R2 g           | R2 drag        | pull/true at -.005 | e20 at -.005      | e20 at .003       | e40 at -.005      | late height miss at -.005")
for k in dict.fromkeys(r["kind"] for r in R):
    q=sorted([r for r in R if r["kind"]==k],key=lambda r:r["seed"]); a=[g(r,-.005)["knob"] for r in q]; b=[g(r,.003)["knob"] for r in q]
    print(f"{k:18s}| {L([r['r2_g'] for r in q],2)} | {L([r['r2_drag'] for r in q],2)} | {L([x['acc']/x['true'] for x in a],2)}     | {L([x['e20'] for x in a],3)} | {L([x['e20'] for x in b],3)} | {L([x['e40'] for x in a],3)} | {L([abs(x['h']-x['htrue']) for x in a],3)}")
q=[r for r in R if r["kind"]==R[0]["kind"]]; print("knob off, e20 at -.005:",{r["kind"]+str(r["seed"]):round(g(r,-.005)["off"]["e20"],3) for r in R if r["kind"]=="push_concat"})

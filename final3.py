"""Final table, fresh seeds 1-3. python final3.py a.json b.json"""
import json,sys; R=[r for f in sys.argv[1:] for r in json.load(open(f))]; g=lambda r,v:[x for x in r["rows"] if abs(x["g"]-v)<1e-9][0]; L=lambda v,n: " ".join(f"{x:.{n}f}" for x in v)
print("Seeds 1 2 3 in each cell. pull = median acceleration over the first 8 imagined frames. miss = mean per-clip pull error. err8 = mean position error over the first 8 frames (share of frame width).")
print(f"{'model':18s}| R2 g            | pull/true at -.005 | miss at -.005        | err8 at -.005     | err8 at .003      | largest median pull miss, 9 settings")
for k in ("push_linear_solve","push_solve","push_concat","solve","concat","concat_pen"):
    q=sorted([r for r in R if r["kind"]==k],key=lambda r:r["seed"]); a=[g(r,-.005)["knob"] for r in q]; b=[g(r,.003)["knob"] for r in q]
    if q: print(f"{k:18s}| {L([r['r2_g'] for r in q],2)}  | {L([x['acc']/x['true'] for x in a],2)}     | {L([x['miss'] for x in a],4)} | {L([x['err8'] for x in a],3)} | {L([x['err8'] for x in b],3)} | {L([max(abs(x['knob']['acc']-x['knob']['true']) for x in r['rows']) for r in q],4)}")
q=[r for r in R if r["kind"]=="push_solve"]; print("knob off: err8 at -.005",L([g(r,-.005)["off"]["err8"] for r in q],3),"| miss",L([g(r,-.005)["off"]["miss"] for r in q],4),"| frames scored at -.005, .003, .009:",L([g(q[0],v)["knob"]["frames"] for v in (-.005,.003,.009)],1))

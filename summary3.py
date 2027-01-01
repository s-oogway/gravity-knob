import json,sys; R=[]
for f in sys.argv[1:]: R+=json.load(open(f))
print(f"{'model':11s} seed | R2 g  drag  slope | pull at -.005 (true) | err -.005 knob/off/random | err .003 | err .009 | size")
for k in ("solve","push_solve","concat"):
    for r in sorted([r for r in R if r["kind"]==k],key=lambda r:r["seed"]):
        w={round(x["g"],4):x for x in r["rows"]}; a,b,c=w[-.005],w[.003],w[.009]; print(f"{k:11s} {r['seed']}    | {r['r2_g']:.3f} {r['r2_drag']:.3f} {r['slope_in']:.2f} | {a['knob']['acc']:+.4f} ({a['knob']['true']:+.4f}) | {a['knob']['err']:.3f} / {a['off']['err']:.3f} / {a['random']['err']:.3f} | {b['knob']['err']:.3f} | {c['knob']['err']:.3f} | {a['knob']['size']:.2f}")

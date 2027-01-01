"""Scores the written predictions (notes/Predictions-open-air.md) on the three fresh seeds. python judge3.py results/open_air_final.json"""
import json,sys; R=json.load(open(sys.argv[1])); g=lambda r,v:[x for x in r["rows"] if abs(x["g"]-v)<1e-9][0]
for k in ("solve","push_solve","concat"):
    q=[r for r in R if r["kind"]==k and r["seed"]>0]; a=[g(r,-.005) for r in q]
    print(f"{k:11s} seeds 1,2,3 | R2 g",[round(r["r2_g"],2) for r in q],"| pull / true at -.005",[round(x["knob"]["acc"]/x["knob"]["true"],2) for x in a],"| error / knob-off error",[round(x["knob"]["err"]/x["off"]["err"],2) for x in a],"| error at -.005",[round(x["knob"]["err"],3) for x in a],"at .003",[round(g(r,.003)["knob"]["err"],3) for r in q],"| largest pull miss over all 9 settings",[round(max(abs(x["knob"]["acc"]-x["knob"]["true"]) for x in r["rows"]),4) for r in q])

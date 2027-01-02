export PYTORCH_ENABLE_MPS_FALLBACK=1; P=".venv/bin/python -W ignore"
while pgrep -f "errbars.py read 8000000" >/dev/null; do sleep 10; done
HOW=kickfar $P errbars.py score results/bars_fresh.json grow_11 grow_12 grow_13 > results/bars_fresh.txt 2>&1; HOW=kick $P errbars.py score results/bars_fresh_nodistance.json grow_11 grow_12 grow_13 > results/bars_fresh_nodistance.txt 2>&1
mkdir -p runs7/smoke; RIVALS=runs7/smoke STEPS=60 $P rivals.py tune 0 ours classical ordinary:0 switchboard:0 memory:0 told:0+4+6 > runs7/smoke.log 2>&1 || exit 1
cp runs7/smoke/z_0.pt runs7/z_0.pt; touch runs7/smoke.done
$P rivals.py tune 0 ours classical ordinary switchboard memory told > runs7/tune_0.log 2>&1

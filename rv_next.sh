export PYTORCH_ENABLE_MPS_FALLBACK=1; P=".venv/bin/python -W ignore"
while [ ! -f runs7/tune_0.done ]; do sleep 20; pgrep -f "rivals.py tune 0" >/dev/null || sleep 20; [ -f runs7/tune_0.done ] || pgrep -f "rivals.py tune 0" >/dev/null || exit 1; done
$P rivals.py tune 1,2 ours $($P choose.py 3 0 2> runs7/choice_round1.txt) > runs7/tune_12.log 2>&1 || exit 1
$P choose.py 1 0 1 2 > runs7/choice.txt 2> runs7/choice_round2.txt; touch runs7/tune_12.done
for s in 14 15 16 17 18 19 20 21 22 23; do $P twins.py $s 4000 solve && SLOT=10 $P twins.py $s 2000 grow || exit 1; done > runs7/fresh_train.log 2>&1
touch runs7/fresh_train.done

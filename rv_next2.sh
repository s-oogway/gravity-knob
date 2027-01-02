# one job at a time: the Mac ran out of memory with three. Replaces rv_next.sh (stopped before it did anything): settings added after the review, then the same steps
export PYTORCH_ENABLE_MPS_FALLBACK=1; P=".venv/bin/python -W ignore"
while [ ! -f runs7/tune_0.done ]; do pgrep -f "rivals.py tune 0" >/dev/null || { sleep 5; [ -f runs7/tune_0.done ] || exit 1; }; sleep 15; done
sh runs7/smoke2.sh > runs7/smoke2.log 2>&1; grep -q "^R6" runs7/smoke2.log || { echo "chain check failed"; exit 1; }      # whole chain, tiny trainings
$P rivals.py tune 0 memory told > runs7/tune_0b.log 2>&1 || exit 1
$P rivals.py tune 1,2 ours $($P choose.py 3 0 2> runs7/choice_round1.txt) > runs7/tune_12.log 2>&1 || exit 1
PICKS=runs7/picks.json $P choose.py 1 0 1 2 > runs7/choice.txt 2> runs7/choice_round2.txt || exit 1; touch runs7/tune_12.done
for s in 14 15 16 17 18 19 20 21 22 23; do $P twins.py $s 4000 solve && SLOT=10 $P twins.py $s 2000 grow || exit 1; done > runs7/fresh_train.log 2>&1
touch runs7/fresh_train.done
ALARM=1 STRESS=runs8/practice2 $P stress.py read 11000000 150 runs6/grow_0.pt runs6/grow_2.pt >> runs8/practice2/log 2>&1      # practice data for the second alarm of test 4
touch runs8/practice2/done

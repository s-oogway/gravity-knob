P=".venv/bin/python -W ignore"
for s in 11 12 13; do $P twins.py $s 4000 solve; SLOT=10 $P twins.py $s 2000 grow; done; touch runs/tw_fresh_a.done
for s in 11 12 13; do $P twins.py $s 6000 concat_true concat_true_silu; done
NOFOLLOW=1 OUT=runs6/nofollow $P twins.py 11 4000 solve; touch runs/tw_fresh.done

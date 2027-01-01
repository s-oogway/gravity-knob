P=".venv/bin/python -W ignore"
for s in 11 12 13; do $P twins.py $s 4000 true_push; done
for s in 11 12 13; do FOLLOW=nearest OUT=runs6/nearest $P twins.py $s 4000 solve; done; touch runs/tw_checks.done

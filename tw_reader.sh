while [ ! -f runs/tw_checks.done ]; do sleep 10; pgrep -f tw_checks.sh >/dev/null || break; done
for s in 11 12 13; do .venv/bin/python -W ignore twins.py $s 6000 concat; done; touch runs/tw_reader.done

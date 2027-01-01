for s in 0 1 2 3; do .venv/bin/python -W ignore twins.py $s 4000 solve; SLOT=10 .venv/bin/python -W ignore twins.py $s 2000 grow; done; touch runs/tw_dev.done

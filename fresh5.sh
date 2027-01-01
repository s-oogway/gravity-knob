for s in 1 2 3; do SLOT=10 .venv/bin/python softbox.py $s 2500 slots_solve; SLOT=10 .venv/bin/python twoballs.py $s 4000 slots; done
for s in 1 2 3; do .venv/bin/python twoballs.py $s 4000 solve concat push; done
touch runs/fresh5.done

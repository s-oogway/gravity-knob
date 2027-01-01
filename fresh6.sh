P=.venv/bin/python
for s in 4 5 6; do $P twoballs.py $s 4000 solve; SLOT=10 $P twoballs.py $s 2000 grow; OUT=runs5/long $P twoballs.py $s 6000 solve concat; done
touch runs/fresh6a.done
for s in 4 5 6; do SLOT=0 OUT=runs5/nocharge $P twoballs.py $s 2000 grow; SLOT=10 OUT=runs5/long $P twoballs.py $s 6000 slots; done
touch runs/fresh6.done

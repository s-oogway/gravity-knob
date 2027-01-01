P=.venv/bin/python
for s in 4 6 7; do OUT=runs5/long $P twoballs.py $s 6000 concat_true concat_true_silu concat_solved; done; touch runs/n1.done
EYE=4 OUT=runs5/swap5 $P twoballs.py 5 4000 solve; EYE=5 OUT=runs5/swap4 $P twoballs.py 4 4000 solve; touch runs/n2.done
for s in 8 9 10; do $P twoballs.py $s 4000 solve; SLOT=10 $P twoballs.py $s 2000 grow; done; touch runs/n3.done
$P -c "
from twoballs import *
for n in range(20,30): print('eye',n,round(share(get_eye(n)),4),flush=True)"; touch runs/neon5.done

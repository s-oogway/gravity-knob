P=.venv/bin/python; while [ ! -f runs/fresh6.done ]; do sleep 10; pgrep -f fresh6.sh >/dev/null || break; done
$P twoballs.py 7 4000 solve; SLOT=10 $P twoballs.py 7 2000 grow; OUT=runs5/long $P twoballs.py 7 6000 solve concat; touch runs/extra7.done

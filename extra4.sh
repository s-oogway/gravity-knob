# the runs the second audit asked for
for s in 1 2 3; do
  CALM=30 .venv/bin/python softbox.py $s 2500 calm_read
  OUT=runs4/long CALM=30 .venv/bin/python softbox.py $s 5000 concat concat_calm
  for w in 100 300; do OUT=runs4/calm$w CALM=$w .venv/bin/python softbox.py $s 2500 concat_calm; done
done
touch runs/extra4.done

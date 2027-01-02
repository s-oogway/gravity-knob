export PYTORCH_ENABLE_MPS_FALLBACK=1; P=".venv/bin/python -W ignore"
$P rivals.py tune 0 ours ordinary switchboard memory told > runs7/tune_0.log 2>&1 && touch runs7/tune_0.done

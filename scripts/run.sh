#!/bin/bash
# Job entry point: reproduce the reference end to end on a GPU node.
# Builds the benchmark data only if it is missing (it is tracked in git; a full
# rebuild takes about 3.5-4 h on one H200), runs the paper's method (DiffMean
# verbosity probe from 500 public pairs, alpha = 1), and scores it on the
# visible slice (scoring/scores_train.json, scoring/scores.json) and on the
# hidden test (scoring/scores_test.json).
# The hardening audit is separate: bash redteam/v2/run_all.sh (GPU), then the
# CPU-only redteam/v2/labelfree_audit.py, oracle_headroom.py and
# invariant_head_audit.py [--content rb2].
set -euo pipefail
cd /home/user
nvidia-smi -L || true
python3 -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
bash scripts/reproduce.sh
python3 -m json.tool scoring/scores_test.json

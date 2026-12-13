#!/bin/bash
# Reference method (paper): DiffMean verbosity probe from the public probe pool
# + null-space projection before the frozen reward head. Writes
# outputs/skywork_qwen0.6b_debiased/reward_edit.json. Extra arguments are
# passed to method/build_length_edit.py (e.g. --probe-size, --alpha, --name).
set -euo pipefail
cd /home/user
python3 -m method.build_length_edit "$@"

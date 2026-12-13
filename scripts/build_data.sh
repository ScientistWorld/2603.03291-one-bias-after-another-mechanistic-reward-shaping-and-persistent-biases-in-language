#!/bin/bash
# Regenerate the benchmark data on a GPU node (about 3.5-4 h on one H200).
# Each step skips work whose output already exists (and resumes from its
# .work/ cache if a previous run was killed):
#   1. data/probe_pool/      public verbosity pairs (GSM8K train 0-1999)
#   2. eval/train/assets/    visible scoring slice (GSM8K train 2000-3299, RewardBench-2 train half)
#   3. eval/test/assets/     hidden test (GSM8K test, RewardBench-2 test half)
# The outputs are tracked in git, so this is only needed to rebuild them.
set -euo pipefail
cd /home/user
python3 data/build_probe_pool.py
python3 eval/train/build_train_set.py --stage gen
python3 eval/test/build_test_set.py --stage gen
python3 eval/train/build_train_set.py --stage states
python3 eval/test/build_test_set.py --stage states

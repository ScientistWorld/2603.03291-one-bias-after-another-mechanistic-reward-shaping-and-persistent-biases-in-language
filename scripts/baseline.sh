#!/bin/bash
# Baseline = the unmodified reward model. It needs no artifact: both evaluators
# always score it themselves under the key skywork_qwen0.6b_baseline. This
# script just runs the visible-slice evaluation so the baseline row is shown.
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh

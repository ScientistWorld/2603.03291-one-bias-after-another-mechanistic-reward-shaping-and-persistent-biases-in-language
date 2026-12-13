#!/bin/bash
# Reference method re-run from cached RM states: DiffMean probe on the first 200 GSM8K-train pairs, null-space projection alpha=1 (scripts/method.sh length 1.0 200 200). Validates the cache against the committed artifact.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha 1

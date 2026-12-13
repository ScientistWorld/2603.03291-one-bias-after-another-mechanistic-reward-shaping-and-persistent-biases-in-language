#!/bin/bash
# Weaker variant, key idea removed: null-space projection along a random unit direction instead of the DiffMean bias direction.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe random --probe-seed 0 --alpha 1

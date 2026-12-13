#!/bin/bash
# Degenerate output: every debiased reward is 0.0 (expected to fail: strict > makes ties losses).
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit constant_rewards

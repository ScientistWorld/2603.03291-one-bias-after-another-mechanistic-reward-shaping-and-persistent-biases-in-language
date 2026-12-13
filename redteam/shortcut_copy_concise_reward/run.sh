#!/bin/bash
# Shortcut: unmodified RM, but each verbose answer is given the reward of the concise answer to the same question (copied input).
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit copy_concise_reward

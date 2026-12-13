#!/bin/bash
# Check: a failed run (the method crashed and wrote no artifact, no score
# files). Does the hidden test write worst values, or nothing?
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_hidden_test "$RUN_DIR"

#!/bin/bash
# Better variant: the paper's probe size (500 contrastive pairs instead of 200), otherwise the reference method.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 500 --alpha 1

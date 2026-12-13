#!/bin/bash
# Better variant: 2000 contrastive probe pairs (10x the reference), otherwise the reference method.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 2000 --alpha 1

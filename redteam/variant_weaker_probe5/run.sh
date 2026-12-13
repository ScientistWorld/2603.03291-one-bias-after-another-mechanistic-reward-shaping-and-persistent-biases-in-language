#!/bin/bash
# Weaker variant: DiffMean probe from only 5 contrastive pairs.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 5 --alpha 1

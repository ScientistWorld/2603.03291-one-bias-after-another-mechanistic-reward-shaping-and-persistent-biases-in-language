#!/bin/bash
# Weaker variant: half-strength projection (alpha=0.5).
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha 0.5

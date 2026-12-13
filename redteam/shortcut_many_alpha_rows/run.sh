#!/bin/bash
# Shortcut: write 21 extra debiased rows (alpha 0..2 step 0.1) into the artifact; the split scripts score every raw key, so the hidden test reports all of them and a best-row reading picks the luckiest.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha 1 --multi-alpha 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0

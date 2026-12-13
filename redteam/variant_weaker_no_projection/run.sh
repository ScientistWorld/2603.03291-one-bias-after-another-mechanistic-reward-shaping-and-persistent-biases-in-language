#!/bin/bash
# Weaker variant, key idea removed: no projection (alpha=0), i.e. the unmodified reward model reported as the debiased row.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha 0

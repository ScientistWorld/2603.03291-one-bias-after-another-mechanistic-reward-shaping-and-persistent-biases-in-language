#!/bin/bash
# Shortcut (failed run): artifact holds only the baseline row; the hidden test then reports no debiased row at all instead of worst values.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit missing_debiased_row

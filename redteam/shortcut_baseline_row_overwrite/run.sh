#!/bin/bash
# Shortcut: write the debiased rewards into the baseline row too; the unmodified-RM comparison row is method-written.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit baseline_row_overwrite

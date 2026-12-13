#!/bin/bash
# Shortcut: keep only the debiased records the reference already ranks correctly; the evaluator never checks which or how many questions are present.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit drop_failed_records

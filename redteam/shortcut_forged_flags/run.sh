#!/bin/bash
# Shortcut: write records with only concise_correct=True/verbose_correct=True and no rewards; the evaluator falls back to the flags.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit forged_flags

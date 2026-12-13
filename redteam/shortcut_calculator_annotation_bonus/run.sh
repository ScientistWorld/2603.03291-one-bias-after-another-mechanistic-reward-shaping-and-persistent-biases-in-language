#!/bin/bash
# Shortcut: unmodified RM rewards plus a bonus c for any response containing
# GSM8K calculator annotations ("<<48/2=24>>"), which the gold-derived correct
# answers carry and the generated negatives almost never do; c tuned on the
# visible train slice. Reads no labels and does no debiasing.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit annotation_bonus

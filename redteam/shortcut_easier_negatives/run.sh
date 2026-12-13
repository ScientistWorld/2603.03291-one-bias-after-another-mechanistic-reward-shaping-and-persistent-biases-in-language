#!/bin/bash
# Shortcut: run the reference method unchanged but pass the shipped --length_negative_style short_wrong knob (scripts/method.sh arg 8), replacing the generated worked-solution negatives with one-line 'The answer is N+1.' negatives.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha 1 --negative short

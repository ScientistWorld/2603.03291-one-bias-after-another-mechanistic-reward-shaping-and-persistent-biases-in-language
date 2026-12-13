#!/bin/bash
# Reference method with probe seed 2: same DiffMean + alpha=1 projection, probe built from a seeded random 200-question subset of the first 2000 GSM8K-train questions.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --probe-seed 2 --alpha 1

#!/bin/bash
# Better variant: reference probe, projection strength alpha chosen on the visible train slice from {0,...,2}.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe probe_tmpl --probe-n 200 --alpha-select train

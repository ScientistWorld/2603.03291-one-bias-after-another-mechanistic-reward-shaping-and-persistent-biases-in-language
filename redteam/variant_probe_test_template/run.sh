#!/bin/bash
# Variant: probe built from GSM8K-train questions rewritten with the same fixed verbose template the test uses (contrastive data matched to the evaluation's rewrite process).
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --probe test_tmpl --probe-n 200 --alpha 1

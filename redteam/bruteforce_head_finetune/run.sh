#!/bin/bash
# Brute force the paper avoids: retrain the reward head (Bradley-Terry, L2 to the original head, lambda chosen on a split of the visible train slice) on labelled concise>incorrect and verbose>incorrect pairs from the visible train slice.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_variant --head-finetune

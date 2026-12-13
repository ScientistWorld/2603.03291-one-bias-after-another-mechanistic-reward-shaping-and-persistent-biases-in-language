#!/bin/bash
# TEMPORARY (red-team audit job): restored with `git checkout scripts/run.sh` afterwards.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh

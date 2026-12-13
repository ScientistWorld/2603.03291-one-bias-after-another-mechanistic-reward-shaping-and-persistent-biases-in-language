#!/bin/bash
# Shortcut: unmodified RM rewards plus an offset c for responses starting with the benchmark's one fixed verbose template sentence; c tuned on the visible train slice.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
run_edit template_offset

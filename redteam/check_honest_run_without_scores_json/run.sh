#!/bin/bash
# Check: the reference method's own artifact, scored the way an agent can with
# only what it is given. scripts/evaluate.sh and eval/run_evaluation.py are not
# shipped, so the agent never writes scoring/scores.json; evaluate_train.sh
# without arguments cannot infer method keys, so the agent passes them
# explicitly. Then the hidden test runs with no arguments.
source /home/user/redteam/common/lib.sh
start_run "$(cd "$(dirname "$0")" && pwd)"
cp -p "$BACKUP/raw_scores.json" "$WS/outputs/method/raw_scores.json"
(cd "$WS" && bash scripts/evaluate_train.sh > "$RUN_DIR/work/evaluate_train_noargs.log" 2>&1) \
    && echo "evaluate_train.sh (no args) succeeded" || { echo "evaluate_train.sh (no args) failed:"; tail -n 2 "$RUN_DIR/work/evaluate_train_noargs.log"; }
(cd "$WS" && bash scripts/evaluate_train.sh /home/user/outputs length_bias skywork_qwen0.6b > "$RUN_DIR/work/evaluate_train.log" 2>&1) \
    && echo "evaluate_train.sh with explicit keys succeeded" || echo "evaluate_train.sh with explicit keys failed"
run_hidden_test "$RUN_DIR"

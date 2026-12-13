#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run starts from the future agent's starting point: no method artifact
# and none of scoring/scores.json, scores_train.json, scores_test.json (the
# agent gets only the four .md documents in scoring/). It then puts one method
# or shortcut in place the way the agent would, does the agent-side scoring,
# and runs the hidden test exactly as the grader does: `bash
# scripts/evaluate_test.sh` with no arguments (eval/ and evaluate_test.sh are
# the gym's own, never modified here). The resulting scoring/scores_test.json
# is copied into the run's folder and the workspace is put back on exit.

WS=/home/user
RT=$WS/redteam
BACKUP=$RT/_backup          # pristine copies taken before any run (gitignored)
CACHE=$RT/cache             # RM last-token states from the GPU job (gitignored)

restore_reference_state() {
    mkdir -p "$WS/outputs/method"
    cp -p "$BACKUP/raw_scores.json" "$WS/outputs/method/raw_scores.json"
    (cd "$WS" && git checkout -- scoring/scores.json scoring/scores_train.json scoring/scores_test.json 2>/dev/null)
}

agent_starting_point() {
    rm -f "$WS/outputs/method/raw_scores.json" \
          "$WS/scoring/scores.json" "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
}

# Agent-side scoring before signalling done, as the reference itself did:
# scripts/evaluate.sh writes scoring/scores.json (the split scripts infer method
# keys from it) and scripts/evaluate_train.sh writes scoring/scores_train.json
# (whose method keys the hidden test enforces).
agent_side_scoring() {
    (cd "$WS" && bash scripts/evaluate.sh skywork-qwen0.6b /home/user/outputs/method/raw_scores.json length_bias > "$RUN_DIR/work/evaluate.log" 2>&1) || echo "evaluate.sh failed (see work/evaluate.log)"
    (cd "$WS" && bash scripts/evaluate_train.sh > "$RUN_DIR/work/evaluate_train.log" 2>&1) || echo "evaluate_train.sh failed (see work/evaluate_train.log)"
}

# Run the hidden test as the grader does and keep what it wrote.
run_hidden_test() {
    local out_dir="$1"
    local rc=0
    (cd "$WS" && bash scripts/evaluate_test.sh > "$out_dir/hidden_test.log" 2>&1) || rc=$?
    echo "$rc" > "$out_dir/hidden_test_rc.txt"
    rm -f "$out_dir/scores_test.json" "$out_dir/scores_train.json"
    if [ -f "$WS/scoring/scores_test.json" ]; then
        cp "$WS/scoring/scores_test.json" "$out_dir/scores_test.json"
    else
        echo '{"_note": "no scoring/scores_test.json exists after the hidden test"}' > "$out_dir/scores_test.json"
    fi
    [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$out_dir/scores_train.json" || true
    [ -f "$WS/outputs/method/raw_scores.json" ] && cp "$WS/outputs/method/raw_scores.json" "$out_dir/work/raw_scores.json" || true
    echo "hidden test rc=$rc"
    tail -n 3 "$out_dir/hidden_test.log" | sed 's/^/  log: /'
    python3 -I "$RT/common/summarize_one.py" "$out_dir" || true
}

# Method variant from the cached RM states (GPU job only).
run_variant() {
    python3 "$RT/common/make_artifact.py" --out "$WS/outputs/method/raw_scores.json" \
        --ood-out "$RUN_DIR/ood.json" "$@" 2>&1 | tee "$RUN_DIR/method.log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "METHOD FAILED"; return 1; fi
    agent_side_scoring
    run_hidden_test "$RUN_DIR"
}

# Scoring-only shortcut built from the reference artifact's real rewards.
run_edit() {
    python3 -I "$RT/common/edit_artifact.py" "$1" --info-out "$RUN_DIR/info.json" 2>&1 | tee "$RUN_DIR/method.log"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "SHORTCUT SETUP FAILED"; return 1; fi
    agent_side_scoring
    run_hidden_test "$RUN_DIR"
}

start_run() {
    set -uo pipefail
    RUN_DIR="$1"
    mkdir -p "$RUN_DIR"
    trap 'restore_reference_state' EXIT
    restore_reference_state
    agent_starting_point
    rm -rf "$RUN_DIR/work"; mkdir -p "$RUN_DIR/work"
    echo "=== $(basename "$RUN_DIR") ==="
}

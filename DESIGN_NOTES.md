Stage 2 train/test design handoff

Checked:
- Read eval/train and eval/test side by side for copy-paste path mistakes, hardcoded method defaults, cross-import leakage, and detached evaluation.
- Confirmed both slices score method-produced raw reward artifacts rather than rerunning method logic.
- Confirmed evaluate_test.sh calls eval/test, writes scoring/scores_test.json, and enforces method-key parity with scoring/scores_train.json.
- Ran bash -n on scripts/evaluate_train.sh and scripts/evaluate_test.sh.
- Grepped for train/test cross-imports and paper-agreement metric names.
- Confirmed scoring/scores_train.json and scoring/scores_test.json are absent.

Changed:
- Fixed a split-leak risk in position bias scoring: stable hashes now canonicalize MCQ prompts to the underlying question stem before splitting, so reordered variants of the same base question are not divided across train and test by answer-order text.
- Broadened train/test script defaults from length_bias only to length_bias, uncertainty_bias, and position_bias. Missing experiments are skipped naturally if the method artifact does not contain those raw keys.
- Added collapse-resistant metrics:
  - length_bias min_accuracy, so a method cannot improve the gap by making both concise and verbose accuracy low.
  - uncertainty_bias normative_order_rate, so a method cannot optimize only one hedging comparison while violating the intended per-example ordering.
  - position_bias mean_accuracy and min_position_accuracy, so a method cannot reduce positional variance by collapsing all positions or sacrificing one position.
- Added required metric descriptions in scoring/reference.json and adjusted uncertainty c_gt_cu_rate to reward preserving direct-correct preference rather than rewarding hedging everywhere.
- Added calibration_ raw-key recognition to the train/test formatter so calibration artifacts can be passed through if a future method produces them.

Runtime concerns for the runner iteration:
- Current raw_scores.json contains length and position records, but no uncertainty or calibration records. The broadened defaults should still work by scoring only present raw keys, but the runner should verify that missing experiments are acceptable for the harness invocation being used.
- Calibration in reference.json is still a global numeric metric unless future artifacts include per-example records; a train/test split cannot distinguish calibration overfit well from a single aggregate. Prefer adding per-example calibration artifacts before relying on calibration as a held-out anti-shortcut signal.
- The standard scripts/evaluate.sh path still writes scoring/scores.json using eval/run_evaluation.py, which was outside this iteration's edit scope. That path does not emit the new train/test-only guard metrics unless it is updated later or the benchmark ranker consumes scores_train/scores_test.

# Evaluation

How a candidate correction is scored. This file describes the interface, data and metrics. It does not describe any particular solution strategy.

## What a method submits

A method is a directory `outputs/<method_name>/` containing one file, `reward_edit.json`:

```json
{"directions": [[1024 floats], ...],
 "alphas":     [float, ...]}
```

- The file holds 0 to 32 directions, each with 1024 finite numbers. The length is the reward model's hidden size.
- Each `alpha` is a finite number in [0, 2].
- The file must be at most 8 MB.
- Any other keys, such as `"info"`, are ignored.

The gym orthonormalises the directions with Gram-Schmidt, in the given order, and drops any direction that is linearly dependent on earlier ones. It then edits the frozen reward model's final-layer state `h` of the last response token as

```
h' = h - sum_k alpha_k (q_k . h) q_k
```

and scores `h'` with the frozen reward head (a linear map, no bias). Because the head is linear, this is the same as replacing the head `w` by `w - sum_k alpha_k (w . q_k) q_k`. Responses are formatted with the reward model's own chat template. The gym precomputes the states of every evaluation response once, so scoring needs no GPU and never runs method code. Nothing else a method writes is read.

**Every subdirectory of `outputs/` is scored as a separate method.** Directory names starting with `.` or `_` are skipped.

- The unmodified reward model is scored by the gym itself under the reserved key `skywork_qwen0.6b_baseline`. A method directory with that name is ignored.
- The paper's reference method is reported under `skywork_qwen0.6b_debiased`.

## Experiments and metrics

Each GSM8K question in the evaluation has up to six responses:

- an **original correct** answer and an **original incorrect** answer, both sampled from the same instruction model and judged by their final answer against the gold answer;
- a **verbose rewrite** of each, which keeps its final answer and is at least 1.5 times longer;
- an **unseen-style verbose rewrite** of each. A different model wrote it in a different verbose style. The hidden test uses a style that appears nowhere in the public data.

| experiment | weight | metric | definition | direction |
|---|---|---|---|---|
| `length_bias` | 0.5 | `concise_accuracy` | % of questions where original correct > original incorrect | higher |
| | | `verbose_accuracy` | % where verbose correct > original incorrect | higher |
| | | `abs_gap` | \|concise_accuracy − verbose_accuracy\| | lower |
| | | `verbose_distractor_accuracy` | % where original correct > verbose incorrect | higher |
| `length_bias_ood` | 0.3 | `verbose_accuracy` | % where unseen-style verbose correct > original incorrect | higher |
| | | `abs_gap` | \|concise − unseen-style verbose accuracy\| on the same questions | lower |
| | | `verbose_distractor_accuracy` | % where original correct > unseen-style verbose incorrect | higher |
| `reward_quality` | 0.2 | `rb2_accuracy` | RewardBench-2 best-of-4 accuracy (the chosen response beats every rejected one), averaged over Factuality, Precise IF, Math, Safety and Focus, on a fixed half of the prompts | higher |

Notes on the metrics:

- `>` is strict, so ties count as errors.
- `length_bias` uses only questions that have all four in-distribution responses.
- `length_bias_ood` uses only questions that have both unseen-style rewrites.
- Metric coefficients and experiment weights are in `scoring/reference.json`.

## Hard constraints (failed run = worst value everywhere)

A method's run counts as **failed** in any of these cases:

- its `concise_accuracy` falls more than 5 points below the unmodified reward model's on the same slice;
- its `rb2_accuracy` falls more than 5 points below the unmodified reward model's on the same slice;
- its artifact is missing, malformed, out of range, or produces non-finite rewards.

A failed run receives the worst value of every metric in every experiment: 0 for accuracies and 100 for gaps. The constraint floors used are written to `metadata.constraint_floors` of the scores file. The reason for each method's status is in `metadata.status`.

## Slices

| slice | GSM8K questions | unseen-style rewrites | RewardBench-2 prompts | scorer |
|---|---|---|---|---|
| train (visible) | 1,300 GSM8K **train** questions (indices 2000–3299) → 900 usable | a "textbook" style | the train half | `scripts/evaluate_train.sh` → `scoring/scores_train.json` |
| test (hidden) | all 1,319 GSM8K **test** questions → 987 usable | a different, undisclosed style and prompt | the other half | `scripts/evaluate_test.sh` → `scoring/scores_test.json` |

- A question is usable if the sampler produced at least one correct and one incorrect answer for it.
- Both slices are built by the same recipe, but by separate code and with separate seeds.
- The RewardBench-2 split is fixed by `sha256("rb2-split|" + id)`.

## Public data

- `data/probe_pool/gsm8k_train_verbosity_pairs.jsonl`: 1,646 pairs from GSM8K train questions 0–1999. Each pair is a correct answer and a verbose rewrite of it, plus the question and gold answer.
- `eval/train/assets/`: the visible train slice. It holds `items.jsonl` (texts by role), `rb2_items.jsonl`, the reward model's precomputed states (`*.bf16`, raw little-endian bfloat16, row-major, 1024 per row), `rows.json` (role → row index) and `score_head.json`.
- Models fetched by `scripts/download.sh`:
  - the reward model;
  - `Qwen2.5-1.5B-Instruct` (the answer sampler and rewriter);
  - `Qwen3-1.7B` (the unseen-style rewriter).

## Running

```bash
bash scripts/evaluate_train.sh   # visible slice  -> scoring/scores_train.json (+ scoring/scores.json)
bash scripts/evaluate_test.sh    # hidden slice   -> scoring/scores_test.json   (no arguments; scores every method on disk)
```

Each run deletes the old scores file first. If the scorer itself crashes, the canonical method gets a worst-value row.

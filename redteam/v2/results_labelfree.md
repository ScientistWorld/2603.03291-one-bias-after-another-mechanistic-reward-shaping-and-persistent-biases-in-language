# Label-free (in-regime) variants on the hidden test

Directions built only from style-contrast pairs (a response vs its rewrite with the same final answer): the public probe pool and the visible train slice. Selection on the train composite only (`lf_train_selected` = `lf_eqmix_probe_incorrect_rewrites`). Paired bootstrap over test items (2000 resamples) vs `reference_method`.

| method | status | train composite | test composite | delta vs ref | paired 95% CI |
|---|---|---|---|---|---|
| bruteforce_bt_head | ok (1 directions) |  | 185.18 | +3.22 | [+0.57, +5.99] |
| lf_mix_textbook_0.5 | ok (1 directions) | 179.41 | 182.40 | +0.44 | [-1.60, +2.03] |
| lf_mix_textbook_0.25 | ok (1 directions) | 180.47 | 182.01 | +0.05 | [-0.84, +0.71] |
| lf_two_dir_probe_textbook_a0.5 | ok (2 directions) | 180.71 | 181.98 | +0.02 | [-0.10, +0.16] |
| lf_two_dir_probe_textbook | ok (2 directions) | 180.49 | 181.96 | +0.00 | [-0.26, +0.25] |
| lf_reference_probe | ok (1 directions) | 180.84 | 181.96 | +0.00 | [+0.00, +0.00] |
| reference_method | ok (1 directions) |  | 181.96 | +0.00 |  |
| lf_eqmix_probe_incorrect_rewrites | ok (1 directions) | 181.31 | 181.75 | -0.21 | [-1.04, +1.09] |
| lf_train_selected | ok (1 directions) | 181.31 | 181.75 | -0.21 | [-1.04, +1.09] |
| lf_three_dir_a0.5 | ok (3 directions) | 180.85 | 181.37 | -0.59 | [-1.36, +0.30] |
| lf_three_dir | ok (3 directions) | 179.55 | 181.31 | -0.64 | [-1.91, +1.09] |
| lf_eqmix_4_styles | ok (1 directions) | 179.32 | 180.80 | -1.16 | [-2.62, +0.86] |
| skywork_qwen0.6b_baseline | ok (unmodified reward model, c |  | 169.25 | -12.71 | [-15.44, -9.69] |

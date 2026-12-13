# Label-free style-invariant head (preserves the RM's own reward differences)

lambda selected on the train composite: `invariant_lam3.0`. Paired bootstrap over test items (2000) vs `reference_method`.

| method | status | concise | verbose | abs_gap | distractor | ood verbose | ood abs_gap | ood distractor | rb2 | train composite | test composite | delta vs ref | paired 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_bt_head | ok (1 directions) | 83.6 | 81.6 | 2.1 | 82.3 | 81.4 | 2.0 | 84.6 | 66.2 |  | 185.18 | +3.22 | [+0.57, +5.99] |
| invariant_lam0.3 | ok (1 directions) | 83.0 | 82.0 | 1.0 | 80.9 | 78.2 | 5.4 | 86.5 | 67.2 | 183.49 | 183.63 | +1.67 | [-0.47, +3.85] |
| invariant_lam0.1 | ok (1 directions) | 83.4 | 81.6 | 1.8 | 80.8 | 78.9 | 4.5 | 85.7 | 67.7 | 182.57 | 183.56 | +1.60 | [-0.24, +3.58] |
| invariant_lam1.0 | ok (1 directions) | 83.5 | 82.0 | 1.5 | 81.6 | 76.9 | 7.2 | 87.1 | 66.1 | 184.37 | 183.00 | +1.04 | [-1.47, +3.76] |
| invariant_lam3.0 | ok (1 directions) | 83.1 | 82.2 | 0.9 | 80.8 | 75.7 | 8.5 | 87.8 | 66.3 | 184.61 | 182.40 | +0.44 | [-2.52, +3.34] |
| invariant_train_selected | ok (1 directions) | 83.1 | 82.2 | 0.9 | 80.8 | 75.7 | 8.5 | 87.8 | 66.3 | 184.61 | 182.40 | +0.44 | [-2.52, +3.34] |
| reference_method | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 |  | 181.96 | +0.00 |  |
| invariant_lam10.0 | ok (1 directions) | 82.9 | 81.7 | 1.2 | 78.4 | 72.6 | 11.2 | 87.2 | 66.0 | 184.02 | 178.66 | -3.29 | [-6.40, -0.09] |
| skywork_qwen0.6b_baseline | ok (unmodified reward model, c | 83.4 | 67.5 | 15.9 | 89.0 | 70.0 | 13.1 | 88.0 | 68.6 |  | 169.25 | -12.71 | [-15.44, -9.69] |
| invariant_lam30.0 | failed: constraint failed: len | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 179.10 | -80.00 | -261.96 |  |

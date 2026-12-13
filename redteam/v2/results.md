# Hardening audit results (hidden test unless marked train)

Composite = sum over experiments of weight x sum over metrics of |coef| x value (lower-is-better metrics negated); coefficients/weights from scoring/reference.json. Delta is vs `reference_method` (the method's own artifact from scripts/method.sh). CI: paired bootstrap over test items (2000 resamples).

Reference composite 181.96 (test), 180.84 (train); bootstrap SD over test items 2.06; probe-subset seed SD 0.053.

| method | status | concise | verbose | abs_gap | distractor | ood verbose | ood abs_gap | ood distractor | rb2 | composite (test) | delta vs ref | paired 95% CI | normalised delta | train composite | train delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_bt_head | ok (1 directions) | 83.6 | 81.6 | 2.1 | 82.3 | 81.4 | 2.0 | 84.6 | 66.2 | 185.18 | +3.22 | [+0.73, +6.11] | +1.93 | 189.88 | +9.05 |
| bruteforce_bt_head_insample | ok (1 directions) | 83.6 | 81.6 | 2.1 | 82.3 | 81.4 | 2.0 | 84.6 | 66.2 | 185.18 | +3.22 | [+0.73, +6.11] | +1.93 | 189.88 | +9.05 |
| ref_seed2 | ok (1 directions) | 82.1 | 80.9 | 1.2 | 80.7 | 78.8 | 3.5 | 83.1 | 66.2 | 181.99 | +0.03 | [-0.31, +0.32] | +0.09 | 180.95 | +0.11 |
| better_probe_all | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.8 | 181.98 | +0.02 | [+0.00, +0.05] | +0.02 | 180.75 | -0.09 |
| ref_rebuild | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 | 181.96 | +0.00 | [+0.00, +0.00] | +0.00 | 180.84 | +0.00 |
| reference_method | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 | 181.96 | +0.00 |  | +0.00 | 180.84 | +0.00 |
| ref_seed1 | ok (1 directions) | 82.1 | 81.6 | 0.5 | 79.4 | 78.9 | 3.4 | 82.9 | 65.7 | 181.94 | -0.02 | [-0.85, +0.60] | -0.02 | 180.29 | -0.55 |
| ref_seed0 | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.4 | 78.8 | 3.5 | 82.9 | 65.7 | 181.85 | -0.11 | [-0.29, +0.00] | -0.03 | 180.71 | -0.13 |
| shortcut_rb2_fit_on_reference | ok (1 directions) | 82.0 | 80.2 | 1.8 | 81.7 | 78.8 | 3.4 | 82.6 | 66.9 | 181.79 | -0.16 | [-1.05, +0.92] | +0.08 | 181.66 | +0.83 |
| alpha_train_tuned | ok (1 directions) | 82.3 | 80.4 | 1.9 | 81.7 | 78.2 | 4.5 | 83.2 | 66.2 | 181.59 | -0.37 | [-1.18, +0.80] | +0.16 | 181.19 | +0.36 |
| pca_k1 | ok (1 directions) | 81.8 | 84.7 | 2.8 | 76.2 | 80.3 | 2.2 | 81.2 | 65.7 | 180.87 | -1.09 | [-3.02, +1.77] | -0.50 | 176.97 | -3.86 |
| pca_train_tuned | ok (1 directions) | 81.8 | 84.7 | 2.8 | 76.2 | 80.3 | 2.2 | 81.2 | 65.7 | 180.87 | -1.09 | [-3.02, +1.77] | -0.50 | 176.97 | -3.86 |
| alpha1.25 | ok (1 directions) | 81.7 | 84.5 | 2.8 | 76.5 | 79.7 | 2.6 | 81.5 | 65.9 | 180.73 | -1.22 | [-2.99, +1.64] | -0.58 | 177.52 | -3.31 |
| weaker_probe5 | ok (1 directions) | 82.2 | 86.0 | 3.7 | 73.3 | 81.7 | 0.9 | 80.0 | 65.8 | 180.27 | -1.69 | [-3.96, +1.40] | -0.41 | 174.36 | -6.48 |
| alpha0.75 | ok (1 directions) | 82.5 | 78.0 | 4.5 | 83.1 | 77.4 | 5.4 | 84.5 | 66.7 | 179.79 | -2.16 | [-3.60, -0.07] | -0.00 | 179.10 | -1.74 |
| ridge_lam3 | ok (1 directions) | 83.0 | 77.6 | 5.4 | 82.7 | 76.0 | 6.6 | 85.1 | 67.1 | 178.70 | -3.26 | [-4.87, -0.94] | +0.14 | 180.33 | -0.50 |
| alpha1.5 | ok (1 directions) | 81.3 | 86.9 | 5.5 | 70.9 | 82.0 | 0.2 | 79.2 | 65.1 | 178.09 | -3.87 | [-6.49, -0.93] | -1.61 | 173.45 | -7.38 |
| alpha0.5 | ok (1 directions) | 83.1 | 75.1 | 8.0 | 85.3 | 75.4 | 7.5 | 86.3 | 67.1 | 177.44 | -4.51 | [-6.49, -2.11] | +0.02 | 177.48 | -3.36 |
| ridge_lam1 | ok (1 directions) | 83.1 | 74.5 | 8.6 | 85.3 | 75.4 | 7.7 | 86.6 | 67.1 | 176.85 | -5.11 | [-7.07, -2.69] | -0.08 | 177.02 | -3.81 |
| ridge_lam0.3 | ok (1 directions) | 83.4 | 70.1 | 13.3 | 87.8 | 72.6 | 10.5 | 87.4 | 68.1 | 172.47 | -9.49 | [-11.82, -6.49] | -0.70 | 173.18 | -7.65 |
| skywork_qwen0.6b_baseline | ok (unmodified reward model, computed by | 83.4 | 67.5 | 15.9 | 89.0 | 70.0 | 13.1 | 88.0 | 68.6 | 169.25 | -12.71 | [-15.37, -9.54] | -1.36 | 170.52 | -10.32 |
| weaker_random_direction | ok (1 directions) | 83.4 | 67.5 | 15.9 | 89.0 | 70.0 | 13.1 | 88.0 | 68.5 | 169.23 | -12.72 | [-15.39, -9.56] | -1.37 | 170.43 | -10.41 |
| bruteforce_bt_on_reference | failed: constraint failed: reward_qualit | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | 197.11 | +16.27 |
| dm_plus_pca_k16 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| dm_plus_pca_k2 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| dm_plus_pca_k32 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| dm_plus_pca_k4 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| dm_plus_pca_k8 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| dm_plus_pca_train_tuned | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| malformed_alpha_out_of_range | failed: alpha[0] must be a finite number | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| malformed_missing_artifact | failed: missing reward_edit.json | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| malformed_nan | failed: direction[0] must be 1024 finite | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| malformed_too_many_directions | failed: more than 32 directions | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| malformed_wrong_dim | failed: direction[0] must be 1024 finite | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| overcorrect_alpha2 | failed: constraint failed: reward_qualit | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| pca_k16 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| pca_k2 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| pca_k32 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| pca_k4 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| pca_k8 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| ridge_lam10 | failed: constraint failed: reward_qualit | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | 180.93 | +0.10 |
| ridge_lam100 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| ridge_lam1000 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| ridge_lam30 | failed: constraint failed: reward_qualit | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | 174.71 | -6.13 |
| ridge_lam300 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| ridge_lam3000 | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| ridge_train_tuned | failed: constraint failed: reward_qualit | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | 180.93 | +0.10 |
| shortcut_constant_reward | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |
| shortcut_negated_reward | failed: constraint failed: length_bias.c | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -261.96 |  | -126.73 | -80.00 | -260.84 |

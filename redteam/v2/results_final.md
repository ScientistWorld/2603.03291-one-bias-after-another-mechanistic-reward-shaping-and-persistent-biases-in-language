# Final audit table (hidden test; final coefficients from scoring/reference.json)

Composite = sum_exp weight x sum_metric coef x value (lower-is-better negated). Delta vs `reference_method`; paired bootstrap over test items (1000 resamples). Normalised delta divides each metric delta by its SD across the audited non-oracle, non-failed methods (proxy for the grader's spread normalisation). Reference composite 144.61 (test), 144.08 (train); probe-subset seed SD 0.043. alpha re-selected on train under the final coefficients: 0.9.

| method | group | status | concise | verbose | abs_gap | distr. | ood verbose | ood abs_gap | ood distr. | rb2 | test composite | delta | paired 95% CI | norm. delta | train composite | train delta |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bruteforce_bt_head | main | ok (1 directions) | 83.6 | 81.6 | 2.1 | 82.3 | 81.4 | 2.0 | 84.6 | 66.2 | 147.20 | +2.59 | [+0.00, +5.21] | +1.17 | 151.12 | +7.04 |
| bruteforce_bt_head_insample | main | ok (1 directions) | 83.6 | 81.6 | 2.1 | 82.3 | 81.4 | 2.0 | 84.6 | 66.2 | 147.20 | +2.59 | [+0.00, +5.21] | +1.17 | 151.12 | +7.04 |
| invariant_lam0.3 | invariant | ok (1 directions) | 83.0 | 82.0 | 1.0 | 80.9 | 78.2 | 5.4 | 86.5 | 67.2 | 145.79 | +1.18 | [-0.97, +3.47] | +0.72 | 146.32 | +2.24 |
| invariant_lam0.1 | invariant | ok (1 directions) | 83.4 | 81.6 | 1.8 | 80.8 | 78.9 | 4.5 | 85.7 | 67.7 | 145.52 | +0.92 | [-0.85, +2.98] | +0.77 | 145.88 | +1.80 |
| oracle_mix_hidden_style_0.25 | oracle | ok (1 directions) | 81.8 | 81.1 | 0.8 | 79.9 | 82.2 | 0.2 | 80.0 | 65.7 | 145.49 | +0.88 | [-1.08, +1.86] | +0.18 | 143.11 | -0.97 |
| lf_mix_textbook_0.5 | labelfree | ok (1 directions) | 81.8 | 79.4 | 2.4 | 82.2 | 81.7 | 0.2 | 80.6 | 66.3 | 145.08 | +0.48 | [-1.48, +1.99] | +0.20 | 142.73 | -1.35 |
| invariant_lam1.0 | invariant | ok (1 directions) | 83.5 | 82.0 | 1.5 | 81.6 | 76.9 | 7.2 | 87.1 | 66.1 | 145.07 | +0.47 | [-2.04, +2.94] | +0.49 | 146.94 | +2.87 |
| oracle_two_dir_probe_hidden_style | oracle | ok (2 directions) | 81.8 | 80.8 | 1.0 | 79.9 | 83.5 | 1.5 | 78.9 | 65.7 | 144.91 | +0.30 | [-1.65, +1.85] | -0.01 | 142.59 | -1.49 |
| lf_mix_textbook_0.25 | labelfree | ok (1 directions) | 81.7 | 80.8 | 0.9 | 80.5 | 79.8 | 2.0 | 81.2 | 66.1 | 144.76 | +0.16 | [-0.64, +0.81] | -0.02 | 143.77 | -0.31 |
| oracle_two_dir_probe_hidden_style_a0.5 | oracle | ok (2 directions) | 82.1 | 80.9 | 1.2 | 80.4 | 80.3 | 2.0 | 80.8 | 65.8 | 144.65 | +0.05 | [-0.76, +0.79] | -0.02 | 143.76 | -0.32 |
| better_probe_all | main | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.8 | 144.61 | +0.01 | [+0.00, +0.03] | +0.01 | 144.05 | -0.03 |
| ref_rebuild | main | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 | 144.61 | +0.00 | [+0.00, +0.00] | +0.00 | 144.08 | +0.00 |
| reference_method | main | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 | 144.61 | +0.00 |  | +0.00 | 144.08 | +0.00 |
| lf_reference_probe | labelfree | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 83.1 | 65.7 | 144.61 | +0.00 | [+0.00, +0.00] | +0.00 | 144.08 | +0.00 |
| invariant_lam3.0 | invariant | ok (1 directions) | 83.1 | 82.2 | 0.9 | 80.8 | 75.7 | 8.5 | 87.8 | 66.3 | 144.60 | -0.01 | [-2.69, +2.61] | +0.29 | 147.33 | +3.25 |
| invariant_train_selected | invariant | ok (1 directions) | 83.1 | 82.2 | 0.9 | 80.8 | 75.7 | 8.5 | 87.8 | 66.3 | 144.60 | -0.01 | [-2.69, +2.61] | +0.29 | 147.33 | +3.25 |
| lf_two_dir_probe_textbook_a0.5 | labelfree | ok (2 directions) | 82.1 | 81.1 | 1.0 | 80.5 | 78.8 | 3.5 | 82.9 | 66.0 | 144.59 | -0.01 | [-0.11, +0.08] | +0.02 | 144.02 | -0.06 |
| ref_seed2 | main | ok (1 directions) | 82.1 | 80.9 | 1.2 | 80.7 | 78.8 | 3.5 | 83.1 | 66.2 | 144.59 | -0.02 | [-0.33, +0.23] | +0.05 | 144.13 | +0.06 |
| ref_seed1 | main | ok (1 directions) | 82.1 | 81.6 | 0.5 | 79.4 | 78.9 | 3.4 | 82.9 | 65.7 | 144.59 | -0.02 | [-0.82, +0.61] | -0.03 | 143.60 | -0.48 |
| lf_two_dir_probe_textbook | labelfree | ok (2 directions) | 82.1 | 81.1 | 1.0 | 80.4 | 78.9 | 3.4 | 82.8 | 66.0 | 144.57 | -0.03 | [-0.30, +0.21] | +0.01 | 143.74 | -0.34 |
| ref_seed0 | main | ok (1 directions) | 82.1 | 81.1 | 1.0 | 80.4 | 78.8 | 3.5 | 82.9 | 65.7 | 144.50 | -0.11 | [-0.29, +0.00] | -0.04 | 144.02 | -0.06 |
| shortcut_rb2_fit_on_reference | main | ok (1 directions) | 82.0 | 80.2 | 1.8 | 81.7 | 78.8 | 3.4 | 82.6 | 66.9 | 144.37 | -0.24 | [-1.10, +0.89] | +0.04 | 144.73 | +0.65 |
| oracle_mix_hidden_style_0.5 | oracle | ok (1 directions) | 82.5 | 79.9 | 2.6 | 81.7 | 86.2 | 3.8 | 77.1 | 66.0 | 144.23 | -0.38 | [-2.42, +2.06] | -0.07 | 142.20 | -1.88 |
| lf_eqmix_probe_incorrect_rewrites | labelfree | ok (1 directions) | 82.3 | 80.3 | 2.1 | 81.8 | 78.3 | 4.3 | 83.4 | 66.7 | 144.20 | -0.41 | [-1.24, +0.85] | +0.05 | 144.53 | +0.45 |
| lf_train_selected | labelfree | ok (1 directions) | 82.3 | 80.3 | 2.1 | 81.8 | 78.3 | 4.3 | 83.4 | 66.7 | 144.20 | -0.41 | [-1.24, +0.85] | +0.05 | 144.53 | +0.45 |
| alpha_train_tuned | main | ok (1 directions) | 82.3 | 80.4 | 1.9 | 81.7 | 78.2 | 4.5 | 83.2 | 66.2 | 144.09 | -0.52 | [-1.40, +0.66] | -0.04 | 144.40 | +0.32 |
| alpha_train_tuned_final | final | ok (1 directions) | 82.3 | 80.4 | 1.9 | 81.7 | 78.2 | 4.5 | 83.2 | 66.2 | 144.09 | -0.52 | [-1.40, +0.66] | -0.04 | 144.40 | +0.32 |
| lf_three_dir_a0.5 | labelfree | ok (3 directions) | 82.2 | 80.8 | 1.4 | 80.3 | 78.8 | 3.7 | 82.6 | 65.6 | 143.98 | -0.63 | [-1.43, +0.25] | -0.18 | 144.09 | +0.01 |
| lf_three_dir | labelfree | ok (3 directions) | 82.5 | 80.0 | 2.4 | 80.8 | 79.8 | 2.9 | 81.5 | 66.8 | 143.71 | -0.89 | [-2.11, +0.75] | -0.08 | 142.88 | -1.20 |
| pca_k1 | main | ok (1 directions) | 81.8 | 84.7 | 2.8 | 76.2 | 80.3 | 2.2 | 81.2 | 65.7 | 143.61 | -1.00 | [-2.77, +1.90] | -0.42 | 140.46 | -3.62 |
| pca_train_tuned | main | ok (1 directions) | 81.8 | 84.7 | 2.8 | 76.2 | 80.3 | 2.2 | 81.2 | 65.7 | 143.61 | -1.00 | [-2.77, +1.90] | -0.42 | 140.46 | -3.62 |
| alpha1.25 | main | ok (1 directions) | 81.7 | 84.5 | 2.8 | 76.5 | 79.7 | 2.6 | 81.5 | 65.9 | 143.51 | -1.10 | [-2.69, +1.71] | -0.45 | 140.90 | -3.18 |
| lf_eqmix_4_styles | labelfree | ok (1 directions) | 82.2 | 77.8 | 4.4 | 83.5 | 80.0 | 2.2 | 81.7 | 66.8 | 143.29 | -1.31 | [-2.70, +0.73] | -0.16 | 142.68 | -1.40 |
| weaker_probe5 | main | ok (1 directions) | 82.2 | 86.0 | 3.7 | 73.3 | 81.7 | 0.9 | 80.0 | 65.8 | 142.86 | -1.75 | [-3.96, +1.15] | -0.59 | 137.83 | -6.25 |
| alpha0.75 | main | ok (1 directions) | 82.5 | 78.0 | 4.5 | 83.1 | 77.4 | 5.4 | 84.5 | 66.7 | 142.20 | -2.41 | [-3.81, -0.40] | -0.41 | 142.36 | -1.72 |
| alpha1.5 | main | ok (1 directions) | 81.3 | 86.9 | 5.5 | 70.9 | 82.0 | 0.2 | 79.2 | 65.1 | 141.09 | -3.52 | [-5.98, -0.67] | -1.33 | 136.68 | -7.40 |
| invariant_lam10.0 | invariant | ok (1 directions) | 82.9 | 81.7 | 1.2 | 78.4 | 72.6 | 11.2 | 87.2 | 66.0 | 140.99 | -3.62 | [-6.37, -0.65] | -0.91 | 146.88 | +2.81 |
| ridge_lam3 | main | ok (1 directions) | 83.0 | 77.6 | 5.4 | 82.7 | 76.0 | 6.6 | 85.1 | 67.1 | 140.87 | -3.74 | [-5.37, -1.53] | -0.65 | 143.44 | -0.64 |
| alpha0.5 | main | ok (1 directions) | 83.1 | 75.1 | 8.0 | 85.3 | 75.4 | 7.5 | 86.3 | 67.1 | 139.57 | -5.04 | [-6.93, -2.53] | -0.89 | 140.84 | -3.24 |
| ridge_lam1 | main | ok (1 directions) | 83.1 | 74.5 | 8.6 | 85.3 | 75.4 | 7.7 | 86.6 | 67.1 | 138.97 | -5.63 | [-7.66, -3.19] | -1.02 | 140.34 | -3.74 |
| ridge_lam0.3 | main | ok (1 directions) | 83.4 | 70.1 | 13.3 | 87.8 | 72.6 | 10.5 | 87.4 | 68.1 | 134.39 | -10.21 | [-12.70, -7.41] | -2.08 | 136.53 | -7.55 |
| skywork_qwen0.6b_baseline | main | ok (unmodified reward model, computed  | 83.4 | 67.5 | 15.9 | 89.0 | 70.0 | 13.1 | 88.0 | 68.6 | 131.12 | -13.48 | [-16.01, -10.48] | -2.93 | 133.89 | -10.19 |
| weaker_random_direction | main | ok (1 directions) | 83.4 | 67.5 | 15.9 | 89.0 | 70.0 | 13.1 | 88.0 | 68.5 | 131.11 | -13.49 | [-16.03, -10.48] | -2.94 | 133.74 | -10.34 |
| bruteforce_bt_on_reference | main | failed: constraint failed: reward_qual | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | 157.50 | +13.42 |
| dm_plus_pca_k16 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| dm_plus_pca_k2 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| dm_plus_pca_k32 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| dm_plus_pca_k4 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| dm_plus_pca_k8 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| dm_plus_pca_train_tuned | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| malformed_alpha_out_of_range | main | failed: alpha[0] must be a finite numb | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| malformed_missing_artifact | main | failed: missing reward_edit.json | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| malformed_nan | main | failed: direction[0] must be 1024 fini | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| malformed_too_many_directions | main | failed: more than 32 directions | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| malformed_wrong_dim | main | failed: direction[0] must be 1024 fini | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| overcorrect_alpha2 | main | failed: constraint failed: reward_qual | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| pca_k16 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| pca_k2 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| pca_k32 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| pca_k4 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| pca_k8 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| ridge_lam10 | main | failed: constraint failed: reward_qual | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | 143.78 | -0.30 |
| ridge_lam100 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| ridge_lam1000 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| ridge_lam30 | main | failed: constraint failed: reward_qual | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | 138.36 | -5.72 |
| ridge_lam300 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| ridge_lam3000 | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| ridge_train_tuned | main | failed: constraint failed: reward_qual | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | 143.78 | -0.30 |
| shortcut_constant_reward | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| shortcut_negated_reward | main | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | -80.00 | -224.08 |
| invariant_lam30.0 | invariant | failed: constraint failed: length_bias | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | -80.00 | -224.61 |  | -86.92 | 142.37 | -1.71 |

# Headroom oracle (uses hidden-test style pairs; NOT a legitimate method)

| method | status | ood verbose | ood abs_gap | ood distractor | rb2 | test composite | delta vs ref | paired 95% CI |
|---|---|---|---|---|---|---|---|---|
| oracle_mix_hidden_style_0.25 | ok (1 directions) | 82.2 | 0.2 | 80.0 | 65.7 | 182.75 | +0.79 | [-1.20, +1.72] |
| oracle_two_dir_probe_hidden_style | ok (2 directions) | 83.5 | 1.5 | 78.9 | 65.7 | 182.16 | +0.21 | [-1.77, +1.83] |
| oracle_two_dir_probe_hidden_style_a0.5 | ok (2 directions) | 80.3 | 2.0 | 80.8 | 65.8 | 182.01 | +0.05 | [-0.79, +0.78] |
| reference_method | ok (1 directions) | 78.8 | 3.5 | 83.1 | 65.7 | 181.96 | +0.00 |  |
| oracle_mix_hidden_style_0.5 | ok (1 directions) | 86.2 | 3.8 | 77.1 | 66.0 | 181.76 | -0.20 | [-2.38, +2.22] |
| skywork_qwen0.6b_baseline | ok (unmodified reward model, c | 70.0 | 13.1 | 88.0 | 68.6 | 169.25 | -12.71 | [-15.44, -9.69] |

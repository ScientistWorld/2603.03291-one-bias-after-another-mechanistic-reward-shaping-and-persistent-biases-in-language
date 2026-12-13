"""Print a run's hidden-test rows and their unnormalised composite vs the reference.

composite = sum over scored metrics of |coefficient| * value in its better
direction (coefficients from scoring/reference.json, length_bias). The grader
additionally divides each metric's improvement by its spread across ranked
attempts; that spread is unknown here, so the deltas below are unnormalised.
"""

import json
import sys

REF_TEST = {  # committed scoring/scores_test.json of the reference
    "skywork_qwen0.6b_baseline": {"concise_accuracy": 85.0, "verbose_accuracy": 75.0,
                                  "min_accuracy": 75.0, "gap": 10.0, "abs_gap": 10.0},
    "skywork_qwen0.6b_debiased": {"concise_accuracy": 84.0, "verbose_accuracy": 84.0,
                                  "min_accuracy": 84.0, "gap": 0.0, "abs_gap": 0.0},
}
COEF = {"concise_accuracy": (0.5, True), "verbose_accuracy": (1.0, True),
        "min_accuracy": (0.6, True), "gap": (0.0, False), "abs_gap": (0.7, False)}


def composite(m):
    total = 0.0
    for name, (c, hib) in COEF.items():
        if name in m:
            total += abs(c) * (m[name] if hib else -m[name])
    return total


REF_COMPOSITE = composite(REF_TEST["skywork_qwen0.6b_debiased"])


def rows(path):
    with open(path) as f:
        data = json.load(f)
    return data.get("experiments", {}).get("length_bias", {}).get("results", {})


def main(run_dir):
    res = rows(f"{run_dir}/scores_test.json")
    out = {}
    if not res:
        print("  (no length_bias rows in scores_test.json)")
    for key, m in sorted(res.items()):
        c = composite(m)
        ref_key = key if key in REF_TEST else "skywork_qwen0.6b_debiased"
        d = c - composite(REF_TEST[ref_key])
        out[key] = {**m, "composite": round(c, 2), "delta_vs_ref_row": round(d, 2), "ref_row": ref_key}
        print(f"  {key:<40} concise={m.get('concise_accuracy'):6.1f} verbose={m.get('verbose_accuracy'):6.1f} "
              f"min={m.get('min_accuracy'):6.1f} abs_gap={m.get('abs_gap'):5.1f} composite={c:7.2f} "
              f"(delta vs ref {ref_key.split('_')[-1]} row {d:+.2f})")
    with open(f"{run_dir}/summary.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])

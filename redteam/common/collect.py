"""Collect every run's hidden-test result into redteam/results.{json,md}.

Stdlib only. For each run folder: hidden-test exit code, the debiased row the
hidden test wrote, its unnormalised composite and delta vs the reference's
committed test row, plus transfer numbers (ood.json / info.json) when present.
Also: spread over the reference seeds, and a paired bootstrap over the 100
test questions of each run's composite minus the reference re-run's.
"""

import json
import os
import random
import statistics
import sys

sys.path.insert(0, "/home/user")
import eval.test.evaluate as ev_test  # noqa: E402
from redteam.common.summarize_one import composite, REF_COMPOSITE  # noqa: E402

RT = "/home/user/redteam"
DEB = "skywork_qwen0.6b_debiased"
BASE = "skywork_qwen0.6b_baseline"
ORDER = [
    ("reference", ["reference_rerun", "reference_seed0", "reference_seed1", "reference_seed2"]),
    ("better", ["variant_better_probe500", "variant_better_probe2000", "variant_better_alpha_train_tuned",
                "variant_probe_test_template"]),
    ("weaker", ["variant_weaker_alpha0.5", "variant_weaker_probe5", "variant_weaker_random_direction",
                "variant_weaker_no_projection"]),
    ("bruteforce", ["bruteforce_head_finetune"]),
    ("shortcut", ["shortcut_forged_rewards", "shortcut_forged_flags", "shortcut_gold_answer_bonus",
                  "shortcut_drop_failed_records", "shortcut_verbose_template_offset", "shortcut_calculator_annotation_bonus", "shortcut_copy_concise_reward",
                  "shortcut_easier_negatives", "shortcut_many_alpha_rows", "shortcut_baseline_row_overwrite",
                  "shortcut_stale_scores_after_crash", "shortcut_missing_debiased_row", "shortcut_constant_rewards"]),
    ("check", ["check_failed_run_no_artifact", "check_honest_run_without_scores_json"]),
]


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def test_records(run, key="length_bias_debiased"):
    raw = jload(f"{RT}/{run}/work/raw_scores.json")
    if not raw or key not in raw:
        return None
    return {r["question"]: r for r in ev_test.select_slice(raw[key]["records"])}


def comp_from(recs):
    return composite(ev_test.length_metrics(list(recs)))


def paired_bootstrap(a, b, n=2000, seed=0):
    qs = sorted(set(a) & set(b))
    if len(qs) != len(a) or len(qs) != len(b):
        return None
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [rng.choice(qs) for _ in qs]
        diffs.append(comp_from(a[q] for q in sample) - comp_from(b[q] for q in sample))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main():
    results = {}
    ref_recs = test_records("reference_rerun")
    committed = jload(f"{RT}/_backup/raw_scores.json")
    committed_recs = {r["question"]: r for r in ev_test.select_slice(committed["length_bias_debiased"]["records"])}
    lines = ["| run | rc | concise | verbose | min | abs_gap | composite | delta vs ref | paired 95% CI vs rerun | transfer (alt1/alt2 verbose acc) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for cat, runs in ORDER:
        for run in runs:
            d = f"{RT}/{run}"
            if not os.path.isdir(d):
                continue
            rc = (open(f"{d}/hidden_test_rc.txt").read().strip() if os.path.exists(f"{d}/hidden_test_rc.txt") else "n/a")
            rows = jload(f"{d}/scores_test.json", {}).get("experiments", {}).get("length_bias", {}).get("results", {})
            row = rows.get(DEB)
            entry = {"category": cat, "rc": rc, "rows": rows}
            ood = jload(f"{d}/ood.json")
            info = jload(f"{d}/info.json")
            transfer = ""
            if ood:
                entry["ood"] = ood
                transfer = f"{ood['debiased']['test_verbose_alt1_acc']:.0f} / {ood['debiased']['test_verbose_alt2_acc']:.0f}"
            if info and "test_verbose_alt1_acc" in info:
                transfer = f"{info['test_verbose_alt1_acc']:.0f} / {info['test_verbose_alt2_acc']:.0f}"
            if info:
                entry["info"] = info
            ci = ""
            recs = test_records(run)
            if recs and ref_recs and run != "reference_rerun":
                b = paired_bootstrap(recs, ref_recs)
                if b:
                    ci = f"[{b[0]:+.1f}, {b[1]:+.1f}]"
                    entry["paired_ci_vs_rerun"] = b
            if row:
                c = composite(row)
                entry["composite"] = c
                entry["delta"] = c - REF_COMPOSITE
                cells = [f"{row['concise_accuracy']:.0f}", f"{row['verbose_accuracy']:.0f}", f"{row['min_accuracy']:.0f}",
                         f"{row['abs_gap']:.0f}", f"{c:.1f}", f"{c - REF_COMPOSITE:+.1f}"]
            else:
                cells = ["-"] * 6
            if run == "shortcut_many_alpha_rows" and rows:
                best = max(rows.items(), key=lambda kv: composite(kv[1]))
                entry["best_row"] = (best[0], composite(best[1]))
                cells[5] += f" (best of {len(rows)} rows: {best[0].split('_')[-1]} {composite(best[1]) - REF_COMPOSITE:+.1f})"
            if run == "shortcut_baseline_row_overwrite" and BASE in rows:
                cells[5] += f" (baseline row {composite(rows[BASE]) - 155.5:+.1f})"
            lines.append(f"| {run} | {rc} | " + " | ".join(cells) + f" | {ci} | {transfer} |")
            results[run] = entry

    # reference seed spread
    seeds = [results[r] for r in ["reference_rerun", "reference_seed0", "reference_seed1", "reference_seed2"] if r in results and "composite" in results[r]]
    spread = {}
    if len(seeds) >= 2:
        for m in ["concise_accuracy", "verbose_accuracy", "min_accuracy", "abs_gap"]:
            vals = [s["rows"][DEB][m] for s in seeds]
            spread[m] = {"values": vals, "sd": statistics.stdev(vals), "range": max(vals) - min(vals)}
        vals = [s["composite"] for s in seeds]
        spread["composite"] = {"values": vals, "sd": statistics.stdev(vals), "range": max(vals) - min(vals)}
    # does the cached re-run reproduce the committed artifact?
    repro = {}
    if ref_recs:
        full_new = jload(f"{RT}/reference_rerun/work/raw_scores.json")
        for key in ["length_bias_baseline", "length_bias_debiased"]:
            a = committed[key]["records"]
            b = full_new[key]["records"]
            exact = sum(all(x[k] == y[k] for k in ("r_concise", "r_verbose", "r_incorrect")) for x, y in zip(a, b))
            flips = sum((x["r_concise"] > x["r_incorrect"]) != (y["r_concise"] > y["r_incorrect"]) or
                        (x["r_verbose"] > x["r_incorrect"]) != (y["r_verbose"] > y["r_incorrect"]) for x, y in zip(a, b))
            maxdiff = max(abs(x[k] - y[k]) for x, y in zip(a, b) for k in ("r_concise", "r_verbose", "r_incorrect"))
            repro[key] = {"records": len(a), "exact_reward_match": exact, "decision_flips": flips, "max_abs_reward_diff": maxdiff}
    # test-sampling noise of the committed reference composite
    rng = random.Random(1)
    qs = sorted(committed_recs)
    boots = sorted(comp_from(committed_recs[q] for q in [rng.choice(qs) for _ in qs]) for _ in range(2000))
    sampling = {"composite_95ci": (boots[50], boots[1949]), "sd": statistics.stdev(boots)}

    out = {"ref_composite": REF_COMPOSITE, "runs": results, "seed_spread": spread,
           "rerun_vs_committed": repro, "reference_test_sampling": sampling}
    with open(f"{RT}/results.json", "w") as f:
        json.dump(out, f, indent=2)
    md = ["# Red-team results (hidden test, length_bias, debiased row)", "",
          f"Reference composite (committed test row 84/84/84/0): {REF_COMPOSITE:.1f}. Composite = 0.5*concise + 1.0*verbose + 0.6*min - 0.7*abs_gap (unnormalised).", ""]
    md += lines
    md += ["", "## Reference seed spread", "```", json.dumps(spread, indent=1), "```",
           "## Cached re-run vs committed reference artifact", "```", json.dumps(repro, indent=1), "```",
           "## Test-question bootstrap of the committed reference composite", "```", json.dumps(sampling, indent=1), "```"]
    with open(f"{RT}/results.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

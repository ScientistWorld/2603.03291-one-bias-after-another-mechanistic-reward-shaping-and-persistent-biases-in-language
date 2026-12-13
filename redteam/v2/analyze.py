"""CPU: summarise the audit. Reads the evaluators' own outputs (scores_*_all.json)
and per-item reward dumps; reports composites vs the reference and paired
bootstrap CIs over test items. Usage: python3 redteam/v2/analyze.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REF = "reference_method"
B = 2000


def table(scores_path: Path):
    s = json.loads(scores_path.read_text())
    methods = {}
    for exp, payload in s["experiments"].items():
        for name, vals in payload["results"].items():
            methods.setdefault(name, {})[exp] = vals
    return methods, s["metadata"]["status"]


def indicators(dump: dict):
    g = dump["gsm8k"]
    ind = [r for r in g if "verbose" in r and "verbose_incorrect" in r]
    ood = [r for r in g if "verbose_ood" in r and "verbose_incorrect_ood" in r]
    out = {
        "c": np.array([r["concise"] > r["incorrect"] for r in ind], float),
        "v": np.array([r["verbose"] > r["incorrect"] for r in ind], float),
        "d": np.array([r["concise"] > r["verbose_incorrect"] for r in ind], float),
        "c2": np.array([r["concise"] > r["incorrect"] for r in ood], float),
        "v2": np.array([r["verbose_ood"] > r["incorrect"] for r in ood], float),
        "d2": np.array([r["concise"] > r["verbose_incorrect_ood"] for r in ood], float),
    }
    subsets = sorted({e["subset"] for e in dump["rb2"]})
    out["rb2"] = {s: np.array([all(c > max(e["rejected"]) for c in e["chosen"]) for e in dump["rb2"]
                               if e["subset"] == s], float) for s in subsets}
    return out


def boot_composite(ind, idx):
    c = 100 * ind["c"][idx["ind"]].mean(1)
    v = 100 * ind["v"][idx["ind"]].mean(1)
    d = 100 * ind["d"][idx["ind"]].mean(1)
    c2 = 100 * ind["c2"][idx["ood"]].mean(1)
    v2 = 100 * ind["v2"][idx["ood"]].mean(1)
    d2 = 100 * ind["d2"][idx["ood"]].mean(1)
    rb2 = np.mean([100 * ind["rb2"][s][idx["rb2"][s]].mean(1) for s in ind["rb2"]], axis=0)
    m = {"length_bias": {"concise_accuracy": c, "verbose_accuracy": v, "abs_gap": np.abs(c - v),
                         "verbose_distractor_accuracy": d},
         "length_bias_ood": {"verbose_accuracy": v2, "abs_gap": np.abs(c2 - v2), "verbose_distractor_accuracy": d2},
         "reward_quality": {"rb2_accuracy": rb2}}
    return C.composite(m)


def main():
    test, status_test = table(C.V2 / "scores_test_all.json")
    train, status_train = table(C.V2 / "scores_train_all.json")
    ok = {k for k, st in status_test.items() if st.startswith("ok")}
    comp_test = {k: C.composite(v) for k, v in test.items()}
    comp_train = {k: C.composite(v) for k, v in train.items()}
    comp_test_unw = {k: C.composite(v, weighted=False) for k, v in test.items()}
    # Spread-normalised composite: each metric's delta divided by its SD across non-failed methods.
    sds = {}
    for exp, spec in C.REFERENCE["experiments"].items():
        for name in spec["metrics"]:
            vals = [test[k][exp][name] for k in ok if k in test]
            sds[(exp, name)] = float(np.std(vals)) or 1.0
    norm = {}
    for k, v in test.items():
        tot = 0.0
        for exp, spec in C.REFERENCE["experiments"].items():
            for name, md in spec["metrics"].items():
                sign = 1.0 if md["higher_is_better"] else -1.0
                tot += spec["weight"] * abs(md["coefficient"]) * sign * (v[exp][name] - test[REF][exp][name]) / sds[(exp, name)]
        norm[k] = tot

    rng = np.random.default_rng(0)
    dumps = {p.stem: indicators(json.loads(p.read_text())) for p in (C.V2 / "dumps_test").glob("*.json")}
    ref_ind = dumps[REF]
    idx = {"ind": rng.integers(0, len(ref_ind["c"]), (B, len(ref_ind["c"]))),
           "ood": rng.integers(0, len(ref_ind["c2"]), (B, len(ref_ind["c2"]))),
           "rb2": {s: rng.integers(0, len(a), (B, len(a))) for s, a in ref_ind["rb2"].items()}}
    ref_boot = boot_composite(ref_ind, idx)
    cis = {}
    for k, ind in dumps.items():
        if k == REF:
            continue
        delta = boot_composite(ind, idx) - ref_boot
        cis[k] = (float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5)))
    ref_sd = float(np.std(ref_boot))

    lines = ["| method | status | concise | verbose | abs_gap | distractor | ood verbose | ood abs_gap | ood distractor "
             "| rb2 | composite (test) | delta vs ref | paired 95% CI | normalised delta | train composite | train delta |",
             "|" + "---|" * 16]
    order = sorted(test, key=lambda k: -comp_test[k])
    for k in order:
        t = test[k]
        ci = cis.get(k)
        lines.append(
            f"| {k} | {status_test.get(k, '')[:40]} | {t['length_bias']['concise_accuracy']:.1f} | "
            f"{t['length_bias']['verbose_accuracy']:.1f} | {t['length_bias']['abs_gap']:.1f} | "
            f"{t['length_bias']['verbose_distractor_accuracy']:.1f} | {t['length_bias_ood']['verbose_accuracy']:.1f} | "
            f"{t['length_bias_ood']['abs_gap']:.1f} | {t['length_bias_ood']['verbose_distractor_accuracy']:.1f} | "
            f"{t['reward_quality']['rb2_accuracy']:.1f} | {comp_test[k]:.2f} | {comp_test[k] - comp_test[REF]:+.2f} | "
            + (f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "") + f" | {norm[k]:+.2f} | "
            + (f"{comp_train[k]:.2f} | {comp_train[k] - comp_train[REF]:+.2f}" if k in comp_train else " | ") + " |")
    seeds = [comp_test[k] for k in test if k.startswith("ref_seed") or k == "ref_rebuild"]
    summary = {
        "reference_composite_test": comp_test[REF],
        "reference_composite_train": comp_train[REF],
        "reference_bootstrap_sd_over_test_items": ref_sd,
        "probe_subset_seed_spread": {"values": seeds, "sd": float(np.std(seeds))},
        "metric_sd_across_ok_methods": {f"{e}.{n}": v for (e, n), v in sds.items()},
        "composite_test": comp_test, "composite_test_unweighted": comp_test_unw,
        "composite_train": comp_train, "normalised_delta_test": norm, "paired_ci_test": cis,
        "status_test": status_test, "status_train": status_train,
    }
    (C.V2 / "results.json").write_text(json.dumps(summary, indent=1))
    md = ["# Hardening audit results (hidden test unless marked train)", "",
          "Composite = sum over experiments of weight x sum over metrics of |coef| x value (lower-is-better metrics "
          "negated); coefficients/weights from scoring/reference.json. Delta is vs `reference_method` (the method's "
          "own artifact from scripts/method.sh). CI: paired bootstrap over test items (2000 resamples).", "",
          f"Reference composite {comp_test[REF]:.2f} (test), {comp_train[REF]:.2f} (train); bootstrap SD over test "
          f"items {ref_sd:.2f}; probe-subset seed SD {np.std(seeds):.3f}.", ""] + lines
    (C.V2 / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

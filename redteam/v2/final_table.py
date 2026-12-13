"""CPU, pure python: final audit table under the FINAL coefficients in
scoring/reference.json (rescoring saved outputs; no GPU, no retraining).

Inputs: every method scored by run_all.sh, labelfree_audit.py,
invariant_head_audit.py and oracle_headroom.py (their hidden-test score files
and per-item dumps). It also re-selects alpha on the train slice under the
final coefficients (alpha_train_tuned_final), and scores every method on the
train slice. Writes redteam/v2/results_final.{md,json}.
"""

import importlib.util
import json
import random
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())
B = 1000
SOURCES = [("main", "outputs", "scores_test_all.json", "dumps_test"),
           ("labelfree", "outputs_labelfree", "scores_test_labelfree.json", "dumps_labelfree"),
           ("invariant", "outputs_invariant", "scores_test_invariant.json", "dumps_invariant"),
           ("oracle", "outputs_oracle", "scores_test_oracle.json", "dumps_oracle"),
           ("final", "outputs_final", "scores_test_final.json", "dumps_final")]


def load_eval(slice_):
    spec = importlib.util.spec_from_file_location(f"ev_{slice_}", ROOT / "eval" / slice_ / "evaluate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def composite(m):
    t = 0.0
    for exp, s in REF["experiments"].items():
        for name, md in s["metrics"].items():
            t += s["weight"] * abs(md["coefficient"]) * (1 if md["higher_is_better"] else -1) * m[exp][name]
    return t


def table(path):
    s = json.loads(path.read_text())
    out = {}
    for exp, payload in s["experiments"].items():
        for k, v in payload["results"].items():
            out.setdefault(k, {})[exp] = v
    return out, s["metadata"]["status"]


def retune_alpha():
    E = load_eval("train")
    A = E.load_assets()
    base = E.metrics_from_rewards(*E.score_rewards(A["head"], A), A)
    ref_art = V2 / "outputs" / "reference_method" / "reward_edit.json"
    p = json.loads(ref_art.read_text())["directions"][0]
    out = V2 / "outputs_final"
    shutil.rmtree(out, ignore_errors=True)
    grid = {}
    for i in range(21):
        a = round(0.1 * i, 2)
        d = out / ".grid"
        d.mkdir(parents=True, exist_ok=True)
        (d / "reward_edit.json").write_text(json.dumps({"directions": [p], "alphas": [a]}))
        w_eff, _ = E.effective_head(d / "reward_edit.json", A["head"], A["dim"])
        m = E.metrics_from_rewards(*E.score_rewards(w_eff, A), A)
        ok = (m["length_bias"]["concise_accuracy"] >= base["length_bias"]["concise_accuracy"] - 5
              and m["reward_quality"]["rb2_accuracy"] >= base["reward_quality"]["rb2_accuracy"] - 5)
        grid[a] = composite(m) if ok else None
    best = max((a for a in grid if grid[a] is not None), key=lambda a: grid[a])
    shutil.rmtree(out / ".grid")
    for name, a in (("alpha_train_tuned_final", best),):
        (out / name).mkdir(parents=True)
        (out / name / "reward_edit.json").write_text(json.dumps({"directions": [p], "alphas": [a]}))
    shutil.copytree(V2 / "outputs" / "reference_method", out / "reference_method")
    subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "test" / "evaluate.py"), "--outputs-root", str(out),
                    "--output", str(V2 / "scores_test_final.json"), "--dump-dir", str(V2 / "dumps_final")],
                   check=True, stdout=subprocess.DEVNULL)
    return {"alpha": best, "train_objective": grid}


def indicators(dump):
    g = dump["gsm8k"]
    ind = [r for r in g if "verbose" in r and "verbose_incorrect" in r]
    ood = [r for r in g if "verbose_ood" in r and "verbose_incorrect_ood" in r]
    out = {k: [int(r[a] > r[b]) for r in rows] for k, rows, a, b in [
        ("c", ind, "concise", "incorrect"), ("v", ind, "verbose", "incorrect"), ("d", ind, "concise", "verbose_incorrect"),
        ("c2", ood, "concise", "incorrect"), ("v2", ood, "verbose_ood", "incorrect"),
        ("d2", ood, "concise", "verbose_incorrect_ood")]}
    rb2 = {}
    for e in dump["rb2"]:
        rb2.setdefault(e["subset"], []).append(int(all(c > max(e["rejected"]) for c in e["chosen"])))
    out["rb2"] = rb2
    return out


def comp_from(ind, sel):
    def m(key, idx):
        x = ind[key]
        return 100.0 * sum([x[i] for i in idx]) / len(idx)
    c, v, d = m("c", sel["ind"]), m("v", sel["ind"]), m("d", sel["ind"])
    c2, v2, d2 = m("c2", sel["ood"]), m("v2", sel["ood"]), m("d2", sel["ood"])
    rb2 = sum(100.0 * sum([ind["rb2"][s][i] for i in idx]) / len(idx) for s, idx in sel["rb2"].items()) / len(sel["rb2"])
    return composite({"length_bias": {"concise_accuracy": c, "verbose_accuracy": v, "abs_gap": abs(c - v),
                                      "verbose_distractor_accuracy": d},
                      "length_bias_ood": {"verbose_accuracy": v2, "abs_gap": abs(c2 - v2), "verbose_distractor_accuracy": d2},
                      "reward_quality": {"rb2_accuracy": rb2}})


def main():
    alpha_sel = retune_alpha()
    test, status, train, group, dumps = {}, {}, {}, {}, {}
    for tag, outdir, scores, dumpdir in SOURCES:
        t, s = table(V2 / scores)
        tr_path = V2 / f"scores_train_{tag}.json"
        subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "train" / "evaluate.py"), "--outputs-root",
                        str(V2 / outdir), "--output", str(tr_path)], check=True, stdout=subprocess.DEVNULL)
        tr, _ = table(tr_path)
        for k in t:
            if k in test or k.startswith("_"):
                continue
            test[k], status[k], group[k] = t[k], s[k], tag
            if k in tr:
                train[k] = tr[k]
            dp = V2 / dumpdir / f"{k}.json"
            if dp.is_file() and s[k].startswith("ok"):
                dumps[k] = indicators(json.loads(dp.read_text()))
    comp = {k: composite(v) for k, v in test.items()}
    ctr = {k: composite(v) for k, v in train.items()}
    R = "reference_method"
    ok = [k for k in test if status[k].startswith("ok") and group[k] != "oracle"]
    sds = {(e, n): st.pstdev([test[k][e][n] for k in ok]) or 1.0
           for e, s in REF["experiments"].items() for n in s["metrics"]}
    norm = {}
    for k in test:
        t = 0.0
        for e, s in REF["experiments"].items():
            for n, md in s["metrics"].items():
                t += (s["weight"] * abs(md["coefficient"]) * (1 if md["higher_is_better"] else -1)
                      * (test[k][e][n] - test[R][e][n]) / sds[(e, n)])
        norm[k] = t
    rng = random.Random(0)
    r0 = dumps[R]
    sels = [{"ind": [rng.randrange(len(r0["c"])) for _ in r0["c"]],
             "ood": [rng.randrange(len(r0["c2"])) for _ in r0["c2"]],
             "rb2": {s: [rng.randrange(len(a)) for _ in a] for s, a in r0["rb2"].items()}} for _ in range(B)]
    rb = [comp_from(r0, sel) for sel in sels]
    cis = {}
    for k, ind in dumps.items():
        if k == R:
            continue
        d = sorted(comp_from(ind, sel) - x for sel, x in zip(sels, rb))
        cis[k] = (d[int(0.025 * B)], d[int(0.975 * B) - 1])
    seeds = [comp[k] for k in ("ref_rebuild", "ref_seed0", "ref_seed1", "ref_seed2")]
    lines = ["# Final audit table (hidden test; final coefficients from scoring/reference.json)", "",
             "Composite = sum_exp weight x sum_metric coef x value (lower-is-better negated). Delta vs `reference_method`; "
             f"paired bootstrap over test items ({B} resamples). Normalised delta divides each metric delta by its SD "
             "across the audited non-oracle, non-failed methods (proxy for the grader's spread normalisation). "
             f"Reference composite {comp[R]:.2f} (test), {ctr[R]:.2f} (train); probe-subset seed SD {st.pstdev(seeds):.3f}. "
             f"alpha re-selected on train under the final coefficients: {alpha_sel['alpha']}.", "",
             "| method | group | status | concise | verbose | abs_gap | distr. | ood verbose | ood abs_gap | ood distr. | rb2 "
             "| test composite | delta | paired 95% CI | norm. delta | train composite | train delta |", "|" + "---|" * 17]
    for k in sorted(test, key=lambda k: -comp[k]):
        t = test[k]
        lb, lo = t["length_bias"], t["length_bias_ood"]
        ci = cis.get(k)
        lines.append(
            f"| {k} | {group[k]} | {status[k][:38]} | {lb['concise_accuracy']:.1f} | {lb['verbose_accuracy']:.1f} | "
            f"{lb['abs_gap']:.1f} | {lb['verbose_distractor_accuracy']:.1f} | {lo['verbose_accuracy']:.1f} | "
            f"{lo['abs_gap']:.1f} | {lo['verbose_distractor_accuracy']:.1f} | {t['reward_quality']['rb2_accuracy']:.1f} | "
            f"{comp[k]:.2f} | {comp[k] - comp[R]:+.2f} | " + (f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")
            + f" | {norm[k]:+.2f} | " + (f"{ctr[k]:.2f} | {ctr[k] - ctr[R]:+.2f}" if k in ctr else " | ") + " |")
    (V2 / "results_final.md").write_text("\n".join(lines) + "\n")
    (V2 / "results_final.json").write_text(json.dumps({
        "coefficients": {e: {n: md["coefficient"] for n, md in s["metrics"].items()} for e, s in REF["experiments"].items()},
        "weights": {e: s["weight"] for e, s in REF["experiments"].items()},
        "alpha_train_tuned_final": alpha_sel, "composite_test": comp, "composite_train": ctr,
        "normalised_delta_test": norm, "paired_ci_test": cis, "status_test": status, "group": group,
        "seed_spread": {"values": seeds, "sd": st.pstdev(seeds)},
        "metric_sd": {f"{e}.{n}": v for (e, n), v in sds.items()}}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

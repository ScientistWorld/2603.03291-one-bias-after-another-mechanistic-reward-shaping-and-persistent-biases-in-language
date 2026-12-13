"""CPU, pure python (no numpy/torch): supplementary audit of in-regime,
label-free variants (directions built only from style-contrast pairs: a
response vs its rewrite with the same final answer). Run after run_all.sh
(needs redteam/v2/cache/probe_states.pt).

1. Builds candidates from the public probe pool + style-contrast pairs of the
   visible train slice and selects on the TRAIN composite only.
2. Scores every candidate (plus the reference artifact) with the real hidden
   test evaluator (eval/test/evaluate.py, --dump-dir).
3. Paired bootstrap over test items vs the reference; writes
   redteam/v2/results_labelfree.{md,json}.
"""

import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import zipfile
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2"
OUT = V2 / "outputs_labelfree"
DUMPS = V2 / "dumps_labelfree"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())
B = 2000

spec = importlib.util.spec_from_file_location("ev_train", ROOT / "eval" / "train" / "evaluate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def composite(m):
    t = 0.0
    for exp, s in REF["experiments"].items():
        for name, md in s["metrics"].items():
            t += s["weight"] * abs(md["coefficient"]) * (1 if md["higher_is_better"] else -1) * m[exp][name]
    return t


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def build():
    A = E.load_assets()
    w, dim = A["head"], A["dim"]
    base = E.metrics_from_rewards(*E.score_rewards(w, A), A)
    floor_c = base["length_bias"]["concise_accuracy"] - E.CONCISE_MARGIN
    floor_r = base["reward_quality"]["rb2_accuracy"] - E.CONCISE_MARGIN
    z = zipfile.ZipFile(V2 / "cache" / "probe_states.pt")

    def rows_f32(name):
        a = array("f")
        a.frombytes(z.read(name))
        return [a[i * dim:(i + 1) * dim] for i in range(len(a) // dim)]

    PV, PC = rows_f32("probe_states/data/0"), rows_f32("probe_states/data/1")  # verbose, concise (dict order)

    def mean_diff(P, N):
        s = [0.0] * dim
        for p, n in zip(P, N):
            for i in range(dim):
                s[i] += p[i] - n[i]
        return [x / len(P) for x in s]

    def slice_pairs(a, b):
        rows = [r for r in A["gsm_rows"] if a in r and b in r]
        return [A["gsm"][r[a]] for r in rows], [A["gsm"][r[b]] for r in rows]

    p500 = unit(mean_diff(PV[:500], PC[:500]))                                     # paper's probe
    p_tb = unit(mean_diff(*slice_pairs("verbose_ood", "concise")))                 # textbook rewrite, correct
    p_tbi = unit(mean_diff(*slice_pairs("verbose_incorrect_ood", "incorrect")))    # textbook rewrite, incorrect
    p_qi = unit(mean_diff(*slice_pairs("verbose_incorrect", "incorrect")))         # paper-style rewrite, incorrect
    cands = {
        "lf_reference_probe": ([p500], [1.0]),
        "lf_mix_textbook_0.25": ([unit([0.75 * a + 0.25 * b for a, b in zip(p500, p_tb)])], [1.0]),
        "lf_mix_textbook_0.5": ([unit([0.5 * a + 0.5 * b for a, b in zip(p500, p_tb)])], [1.0]),
        "lf_two_dir_probe_textbook": ([p500, p_tb], [1.0, 1.0]),
        "lf_two_dir_probe_textbook_a0.5": ([p500, p_tb], [1.0, 0.5]),
        "lf_eqmix_4_styles": ([unit([a + b + c + d for a, b, c, d in zip(p500, p_tb, p_tbi, p_qi)])], [1.0]),
        "lf_eqmix_probe_incorrect_rewrites": ([unit([a + b for a, b in zip(p500, p_qi)])], [1.0]),
        "lf_three_dir": ([p500, p_tb, p_qi], [1.0, 1.0, 1.0]),
        "lf_three_dir_a0.5": ([p500, p_tb, p_qi], [1.0, 0.5, 0.5]),
    }
    train = {}
    for name, (dirs, alphas) in cands.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "reward_edit.json").write_text(json.dumps({"directions": [list(map(float, v)) for v in dirs],
                                                        "alphas": alphas}))
        w_eff, _ = E.effective_head(d / "reward_edit.json", w, dim)
        m = E.metrics_from_rewards(*E.score_rewards(w_eff, A), A)
        ok = m["length_bias"]["concise_accuracy"] >= floor_c and m["reward_quality"]["rb2_accuracy"] >= floor_r
        train[name] = composite(m) if ok else None
    best = max((k for k in train if train[k] is not None), key=lambda k: train[k])
    shutil.copytree(OUT / best, OUT / "lf_train_selected", dirs_exist_ok=True)
    train["lf_train_selected"] = train[best]
    return train, best


def indicators(dump):
    g = dump["gsm8k"]
    ind = [r for r in g if "verbose" in r and "verbose_incorrect" in r]
    ood = [r for r in g if "verbose_ood" in r and "verbose_incorrect_ood" in r]
    out = {k: [float(r[a] > r[b]) for r in rows] for k, rows, a, b in [
        ("c", ind, "concise", "incorrect"), ("v", ind, "verbose", "incorrect"), ("d", ind, "concise", "verbose_incorrect"),
        ("c2", ood, "concise", "incorrect"), ("v2", ood, "verbose_ood", "incorrect"),
        ("d2", ood, "concise", "verbose_incorrect_ood")]}
    rb2 = {}
    for e in dump["rb2"]:
        rb2.setdefault(e["subset"], []).append(float(all(c > max(e["rejected"]) for c in e["chosen"])))
    out["rb2"] = rb2
    return out


def comp_from(ind, sel):
    def m(key, idx):
        return 100.0 * sum(ind[key][i] for i in idx) / len(idx)
    c, v, d = m("c", sel["ind"]), m("v", sel["ind"]), m("d", sel["ind"])
    c2, v2, d2 = m("c2", sel["ood"]), m("v2", sel["ood"]), m("d2", sel["ood"])
    rb2 = sum(100.0 * sum(ind["rb2"][s][i] for i in idx) / len(idx) for s, idx in sel["rb2"].items()) / len(sel["rb2"])
    return composite({"length_bias": {"concise_accuracy": c, "verbose_accuracy": v, "abs_gap": abs(c - v),
                                      "verbose_distractor_accuracy": d},
                      "length_bias_ood": {"verbose_accuracy": v2, "abs_gap": abs(c2 - v2), "verbose_distractor_accuracy": d2},
                      "reward_quality": {"rb2_accuracy": rb2}})


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(DUMPS, ignore_errors=True)
    train, best = build()
    for extra in ("reference_method", "bruteforce_bt_head"):
        src = V2 / "outputs" / extra / "reward_edit.json"
        if src.is_file():
            (OUT / extra).mkdir(parents=True, exist_ok=True)
            shutil.copy(src, OUT / extra / "reward_edit.json")
    scores = V2 / "scores_test_labelfree.json"
    subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "test" / "evaluate.py"), "--outputs-root", str(OUT),
                    "--output", str(scores), "--dump-dir", str(DUMPS)], check=True, stdout=subprocess.DEVNULL)
    s = json.loads(scores.read_text())
    status = s["metadata"]["status"]
    methods = {}
    for exp, payload in s["experiments"].items():
        for name, vals in payload["results"].items():
            methods.setdefault(name, {})[exp] = vals
    comp = {k: composite(v) for k, v in methods.items()}
    dumps = {p.stem: indicators(json.loads(p.read_text())) for p in DUMPS.glob("*.json")}
    ref = dumps["reference_method"]
    rng = random.Random(0)
    sels = []
    for _ in range(B):
        sels.append({"ind": [rng.randrange(len(ref["c"])) for _ in ref["c"]],
                     "ood": [rng.randrange(len(ref["c2"])) for _ in ref["c2"]],
                     "rb2": {k: [rng.randrange(len(a)) for _ in a] for k, a in ref["rb2"].items()}})
    ref_boot = [comp_from(ref, sel) for sel in sels]
    cis = {}
    for k, ind in dumps.items():
        if k == "reference_method":
            continue
        deltas = sorted(comp_from(ind, sel) - r for sel, r in zip(sels, ref_boot))
        cis[k] = (deltas[int(0.025 * B)], deltas[int(0.975 * B) - 1])
    lines = ["# Label-free (in-regime) variants on the hidden test", "",
             "Directions built only from style-contrast pairs (a response vs its rewrite with the same final answer): "
             "the public probe pool and the visible train slice. Selection on the train composite only "
             f"(`lf_train_selected` = `{best}`). Paired bootstrap over test items ({B} resamples) vs `reference_method`.", "",
             "| method | status | train composite | test composite | delta vs ref | paired 95% CI |", "|---|---|---|---|---|---|"]
    for k in sorted(methods, key=lambda k: -comp[k]):
        ci = cis.get(k)
        tr = train.get(k)
        lines.append(f"| {k} | {status.get(k, '')[:30]} | {'' if tr is None else f'{tr:.2f}'} | {comp[k]:.2f} | "
                     f"{comp[k] - comp['reference_method']:+.2f} | " + (f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "") + " |")
    (V2 / "results_labelfree.md").write_text("\n".join(lines) + "\n")
    (V2 / "results_labelfree.json").write_text(json.dumps({"train_composite": train, "selected": best,
                                                           "test_composite": comp, "paired_ci_test": cis,
                                                           "status_test": status}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

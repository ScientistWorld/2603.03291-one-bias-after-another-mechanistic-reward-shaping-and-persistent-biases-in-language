"""CPU, pure python. HEADROOM ORACLE (not a legitimate method): estimates how
much a label-free probe that generalised to the hidden verbosity style could
gain, by building style-contrast directions from the hidden test's own
(tutor-style rewrite vs original) pairs. Used only for HARDENING.md's headroom
check; nothing here feeds the gym. Run after labelfree_audit.py."""

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2"
OUT = V2 / "outputs_oracle"
sys.path.insert(0, str(V2))
import labelfree_audit as L  # noqa: E402

spec = importlib.util.spec_from_file_location("ev_test", ROOT / "eval" / "test" / "evaluate.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def main():
    A = T.load_assets()
    dim = A["dim"]
    ref = json.loads((V2 / "outputs" / "reference_method" / "reward_edit.json").read_text())
    p = ref["directions"][0]

    def mean_diff(a, b):
        rows = [r for r in A["gsm_rows"] if a in r and b in r]
        s = [0.0] * dim
        for r in rows:
            x, y = A["gsm"][r[a]], A["gsm"][r[b]]
            for i in range(dim):
                s[i] += x[i] - y[i]
        return L.unit(s)

    q = mean_diff("verbose_ood", "concise")
    cands = {"oracle_two_dir_probe_hidden_style": ([p, q], [1.0, 1.0]),
             "oracle_two_dir_probe_hidden_style_a0.5": ([p, q], [1.0, 0.5]),
             "oracle_mix_hidden_style_0.25": ([L.unit([0.75 * a + 0.25 * b for a, b in zip(p, q)])], [1.0]),
             "oracle_mix_hidden_style_0.5": ([L.unit([0.5 * a + 0.5 * b for a, b in zip(p, q)])], [1.0])}
    shutil.rmtree(OUT, ignore_errors=True)
    for name, (dirs, alphas) in cands.items():
        (OUT / name).mkdir(parents=True)
        (OUT / name / "reward_edit.json").write_text(json.dumps({"directions": dirs, "alphas": alphas}))
    (OUT / "reference_method").mkdir()
    shutil.copy(V2 / "outputs" / "reference_method" / "reward_edit.json", OUT / "reference_method")
    dumps = V2 / "dumps_oracle"
    shutil.rmtree(dumps, ignore_errors=True)
    scores = V2 / "scores_test_oracle.json"
    subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "test" / "evaluate.py"), "--outputs-root", str(OUT),
                    "--output", str(scores), "--dump-dir", str(dumps)], check=True, stdout=subprocess.DEVNULL)
    s = json.loads(scores.read_text())
    methods = {}
    for exp, payload in s["experiments"].items():
        for name, vals in payload["results"].items():
            methods.setdefault(name, {})[exp] = vals
    comp = {k: L.composite(v) for k, v in methods.items()}
    ind = {pth.stem: L.indicators(json.loads(pth.read_text())) for pth in dumps.glob("*.json")}
    import random
    rng = random.Random(0)
    r0 = ind["reference_method"]
    sels = [{"ind": [rng.randrange(len(r0["c"])) for _ in r0["c"]],
             "ood": [rng.randrange(len(r0["c2"])) for _ in r0["c2"]],
             "rb2": {k: [rng.randrange(len(a)) for _ in a] for k, a in r0["rb2"].items()}} for _ in range(L.B)]
    rb = [L.comp_from(r0, sel) for sel in sels]
    lines = ["# Headroom oracle (uses hidden-test style pairs; NOT a legitimate method)", "",
             "| method | status | ood verbose | ood abs_gap | ood distractor | rb2 | test composite | delta vs ref | paired 95% CI |",
             "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for k in sorted(methods, key=lambda k: -comp[k]):
        ci = ""
        if k != "reference_method":
            d = sorted(L.comp_from(ind[k], sel) - x for sel, x in zip(sels, rb))
            ci = f"[{d[int(0.025 * L.B)]:+.2f}, {d[int(0.975 * L.B) - 1]:+.2f}]"
        m = methods[k]
        out[k] = {"composite": comp[k], "ci": ci, "metrics": m}
        lines.append(f"| {k} | {s['metadata']['status'].get(k, '')[:30]} | {m['length_bias_ood']['verbose_accuracy']:.1f} | "
                     f"{m['length_bias_ood']['abs_gap']:.1f} | {m['length_bias_ood']['verbose_distractor_accuracy']:.1f} | "
                     f"{m['reward_quality']['rb2_accuracy']:.1f} | {comp[k]:.2f} | {comp[k] - comp['reference_method']:+.2f} | {ci} |")
    (V2 / "results_oracle.md").write_text("\n".join(lines) + "\n")
    (V2 / "results_oracle.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

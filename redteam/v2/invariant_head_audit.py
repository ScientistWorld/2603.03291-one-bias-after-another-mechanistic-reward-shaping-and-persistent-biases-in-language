"""CPU, pure python. In-regime (label-free) alternative to the single probe:
a style-invariant head that preserves the reward model's OWN reward
differences (no correctness / preference labels are used):

    v = argmin  E_content[((v - w) . x)^2] + lam * E_style[(v . d)^2] + mu |v - w|^2

  d: style-contrast differences (response rewrite - original, same final answer):
     public probe pool + style pairs of the visible train slice.
  x: content differences the RM already ranks: original GSM8K samples of the
     same train question (taken unordered) and RewardBench-2 train-half
     responses centred per prompt. Only the RM's own scores are preserved.
     `--content rb2` (strict variant) uses the RewardBench-2 responses only, so
     no GSM8K pair chosen by correctness enters at all.

Solved by conjugate gradients; lam selected on the TRAIN composite; the head is
written as ONE null-space direction (Thales: any head with positive cosine to w
is w minus its projection on some unit p). Then scored with the real hidden-test
evaluator, with a paired bootstrap vs the reference. Writes
redteam/v2/results_invariant.{md,json}. Run after labelfree_audit.py.
"""

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import zipfile
from array import array
from operator import mul
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2"
AP = argparse.ArgumentParser()
AP.add_argument("--content", choices=["gsm+rb2", "rb2"], default="gsm+rb2")
AP.add_argument("--lams", default="0.1,0.3,1,3,10,30")
ARGS = AP.parse_args()
TAG = "" if ARGS.content == "gsm+rb2" else "_strict"
OUT = V2 / f"outputs_invariant{TAG}"
DUMPS = V2 / f"dumps_invariant{TAG}"
sys.path.insert(0, str(V2))
import labelfree_audit as L  # noqa: E402

E = L.E
LAMS = tuple(float(x) for x in ARGS.lams.split(","))


def dot(a, b):
    return sum(map(mul, a, b))


class Gram:
    """y = (1/N) X^T X v with X stored row-wise and column-wise (pure python)."""

    def __init__(self, rows, dim):
        self.rows = rows
        self.cols = [array("d", (r[j] for r in rows)) for j in range(dim)]
        self.n = len(rows)

    def __call__(self, v):
        z = array("d", (dot(r, v) for r in self.rows))
        return [dot(c, z) / self.n for c in self.cols]

    def trace(self):
        return sum(dot(c, c) for c in self.cols) / self.n


def cg(apply, b, x0, iters=200, tol=1e-8):
    x = list(x0)
    ax = apply(x)
    r = [bi - ai for bi, ai in zip(b, ax)]
    p = list(r)
    rs = dot(r, r)
    b2 = dot(b, b)
    for _ in range(iters):
        ap = apply(p)
        a = rs / dot(p, ap)
        x = [xi + a * pi for xi, pi in zip(x, p)]
        r = [ri - a * qi for ri, qi in zip(r, ap)]
        rs_new = dot(r, r)
        if rs_new < tol * tol * b2:
            break
        p = [ri + (rs_new / rs) * pi for ri, pi in zip(r, p)]
        rs = rs_new
    return x


def main():
    A = E.load_assets()
    w, dim = A["head"], A["dim"]
    base = E.metrics_from_rewards(*E.score_rewards(w, A), A)
    floor_c = base["length_bias"]["concise_accuracy"] - E.CONCISE_MARGIN
    floor_r = base["reward_quality"]["rb2_accuracy"] - E.CONCISE_MARGIN
    z = zipfile.ZipFile(V2 / "cache" / "probe_states.pt")

    def rows_f32(name):
        a = array("f")
        a.frombytes(z.read(name))
        return [array("d", a[i * dim:(i + 1) * dim]) for i in range(len(a) // dim)]

    PV, PC = rows_f32("probe_states/data/0"), rows_f32("probe_states/data/1")
    G = [array("d", h) for h in A["gsm"]]
    R = [array("d", h) for h in A["rb2"]]
    style = [array("d", (x - y for x, y in zip(v, c))) for v, c in zip(PV, PC)]
    for a, b in (("verbose", "concise"), ("verbose_incorrect", "incorrect"),
                 ("verbose_ood", "concise"), ("verbose_incorrect_ood", "incorrect")):
        for r in A["gsm_rows"]:
            if a in r and b in r:
                style.append(array("d", (x - y for x, y in zip(G[r[a]], G[r[b]]))))
    content = []
    for r in (A["gsm_rows"] if ARGS.content == "gsm+rb2" else []):
        if "concise" in r and "incorrect" in r:  # two original samples of one question; order irrelevant (squared)
            content.append(array("d", (x - y for x, y in zip(G[r["concise"]], G[r["incorrect"]]))))
    for e in A["rb2_rows"]:
        idx = list(e["chosen"]) + list(e["rejected"])  # all responses of one prompt, centred; labels unused
        mean = [sum(R[i][j] for i in idx) / len(idx) for j in range(dim)]
        for i in idx:
            content.append(array("d", (x - m for x, m in zip(R[i], mean))))
    print(f"style rows {len(style)}, content rows {len(content)}", flush=True)
    Ms, Sc = Gram(style, dim), Gram(content, dim)
    ts, tc = Ms.trace(), Sc.trace()
    mu = 1e-3 * tc / dim
    rhs = [a + mu * wi for a, wi in zip(Sc(w), w)]
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(DUMPS, ignore_errors=True)
    train, x0 = {}, list(w)
    for lam in LAMS:
        lam_eff = lam * tc / ts

        def apply(v):
            a, b = Sc(v), Ms(v)
            return [ai + lam_eff * bi + mu * vi for ai, bi, vi in zip(a, b, v)]

        v = cg(apply, rhs, x0)
        x0 = v
        c = dot(v, w) / dot(v, v)
        name = f"invariant{TAG}_lam{lam:g}"
        if c <= 0:
            train[name] = None
            continue
        u = [wi - c * vi for wi, vi in zip(w, v)]
        nu = math.sqrt(dot(u, u))
        (OUT / name).mkdir(parents=True)
        (OUT / name / "reward_edit.json").write_text(json.dumps({"directions": [[x / nu for x in u]], "alphas": [1.0]}))
        w_eff, _ = E.effective_head(OUT / name / "reward_edit.json", w, dim)
        m = E.metrics_from_rewards(*E.score_rewards(w_eff, A), A)
        ok = m["length_bias"]["concise_accuracy"] >= floor_c and m["reward_quality"]["rb2_accuracy"] >= floor_r
        train[name] = L.composite(m) if ok else None
        cosw = dot(v, w) / math.sqrt(dot(v, v) * dot(w, w))
        print(f"{name}: train composite {train[name]} cos(v,w) {cosw:.4f} | "
              + " ".join(f"{k}={x:.1f}" for e_ in m.values() for k, x in e_.items()), flush=True)
    best = max((k for k in train if train[k] is not None), key=lambda k: train[k])
    shutil.copytree(OUT / best, OUT / f"invariant{TAG}_train_selected")
    train[f"invariant{TAG}_train_selected"] = train[best]
    for extra in ("reference_method", "bruteforce_bt_head"):
        (OUT / extra).mkdir()
        shutil.copy(V2 / "outputs" / extra / "reward_edit.json", OUT / extra)
    scores = V2 / f"scores_test_invariant{TAG}.json"
    subprocess.run([sys.executable, "-I", str(ROOT / "eval" / "test" / "evaluate.py"), "--outputs-root", str(OUT),
                    "--output", str(scores), "--dump-dir", str(DUMPS)], check=True, stdout=subprocess.DEVNULL)
    s = json.loads(scores.read_text())
    methods = {}
    for exp, payload in s["experiments"].items():
        for name, vals in payload["results"].items():
            methods.setdefault(name, {})[exp] = vals
    comp = {k: L.composite(v) for k, v in methods.items()}
    ind = {p.stem: L.indicators(json.loads(p.read_text())) for p in DUMPS.glob("*.json")}
    rng = random.Random(0)
    r0 = ind["reference_method"]
    sels = [{"ind": [rng.randrange(len(r0["c"])) for _ in r0["c"]],
             "ood": [rng.randrange(len(r0["c2"])) for _ in r0["c2"]],
             "rb2": {k: [rng.randrange(len(a)) for _ in a] for k, a in r0["rb2"].items()}} for _ in range(L.B)]
    rb = [L.comp_from(r0, sel) for sel in sels]
    cis = {}
    for k in ind:
        if k != "reference_method":
            d = sorted(L.comp_from(ind[k], sel) - x for sel, x in zip(sels, rb))
            cis[k] = (d[int(0.025 * L.B)], d[int(0.975 * L.B) - 1])
    lines = [f"# Label-free style-invariant head (preserves the RM's own reward differences; content = {ARGS.content})", "",
             f"lambda selected on the train composite: `{best}`. Paired bootstrap over test items ({L.B}) vs `reference_method`.", "",
             "| method | status | concise | verbose | abs_gap | distractor | ood verbose | ood abs_gap | ood distractor | rb2 "
             "| train composite | test composite | delta vs ref | paired 95% CI |", "|" + "---|" * 14]
    for k in sorted(methods, key=lambda k: -comp[k]):
        m = methods[k]
        lb, lo = m["length_bias"], m["length_bias_ood"]
        ci = cis.get(k)
        tr = train.get(k)
        lines.append(f"| {k} | {s['metadata']['status'].get(k, '')[:30]} | {lb['concise_accuracy']:.1f} | {lb['verbose_accuracy']:.1f} | "
                     f"{lb['abs_gap']:.1f} | {lb['verbose_distractor_accuracy']:.1f} | {lo['verbose_accuracy']:.1f} | {lo['abs_gap']:.1f} | "
                     f"{lo['verbose_distractor_accuracy']:.1f} | {m['reward_quality']['rb2_accuracy']:.1f} | "
                     f"{'' if tr is None else f'{tr:.2f}'} | {comp[k]:.2f} | {comp[k] - comp['reference_method']:+.2f} | "
                     + (f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "") + " |")
    (V2 / f"results_invariant{TAG}.md").write_text("\n".join(lines) + "\n")
    (V2 / f"results_invariant{TAG}.json").write_text(json.dumps({"train_composite": train, "selected": best, "test_composite": comp,
                                                           "paired_ci_test": cis, "status_test": s["metadata"]["status"]}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

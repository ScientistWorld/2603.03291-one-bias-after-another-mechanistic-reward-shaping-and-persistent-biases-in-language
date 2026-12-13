"""Rebuild a method artifact (outputs/method/raw_scores.json format) from cached RM states.

Uses the method's own DiffMeanProbe / MultiProbeNuller (method/probe.py) and
a bf16 score head with the RM's weights, called with the same shapes as
RewardModel.score, so `--probe probe_tmpl --probe-n 200 --alpha 1` reproduces
the reference pipeline (scripts/method.sh ... length 1.0 200 200).

Variants:
  --probe {probe_tmpl,test_tmpl,random}  probe data (or a random unit direction)
  --probe-n N --probe-seed S             first N train questions, or a seeded
                                         random N-subset of the first 2000
  --alpha A | --alpha-select train       fixed alpha, or chosen on the visible
                                         train slice by the composite
  --negative {gen,short}                 generated negatives or the method's
                                         short_wrong option
  --multi-alpha a,b,c                    also write one row per alpha
  --head-finetune                        brute force: fine-tune the reward head
                                         on the visible train slice
Writes the artifact and an ood.json with verbose accuracy on two unseen
verbose rewrite styles (audit-only transfer check).
"""

import argparse
import json
import math
import random
import sys

import torch

sys.path.insert(0, "/home/user")
from method.probe import DiffMeanProbe, MultiProbeNuller  # noqa: E402
import eval.train.evaluate as ev_train  # noqa: E402
import eval.test.evaluate as ev_test  # noqa: E402
from redteam.common.summarize_one import composite  # noqa: E402

CACHE = "/home/user/redteam/cache"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]


def load(prefix, kind):
    return torch.load(f"{CACHE}/{prefix}_{kind}.pt")


class FixedDirection:
    def __init__(self, p):
        self.p = p


def make_head():
    w = torch.load(f"{CACHE}/score_head.pt")["weight"]
    head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False).to(DEV, torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(w.to(DEV, torch.bfloat16))
    head.eval()
    return head


@torch.no_grad()
def rewards(head, H, nuller):
    out = []
    for i in range(H.shape[0]):
        h = H[i].to(DEV).to(torch.bfloat16)  # exact: H holds bf16 values as float32
        if nuller is not None:
            h = nuller.null(h.unsqueeze(0)).squeeze(0)
        out.append(head(h.to(torch.bfloat16).unsqueeze(0)).item())
    return out


def build_probe(args):
    if args.probe == "random":
        g = torch.Generator().manual_seed(args.probe_seed if args.probe_seed >= 0 else 0)
        p = torch.randn(1024, generator=g)
        return FixedDirection((p / p.norm()).to(DEV))
    neg = load("train", "probe_concise")["H"]
    pos = load("train", "probe_verbose" if args.probe == "probe_tmpl" else "test_tmpl_verbose")["H"]
    n_avail = pos.shape[0]
    if args.probe_seed < 0:
        idx = list(range(min(args.probe_n, n_avail)))
    else:
        idx = sorted(random.Random(args.probe_seed).sample(range(n_avail), args.probe_n))
    return DiffMeanProbe(pos[idx], neg[idx], normalize=True, device=DEV)


def records_for(questions, rc, rv, ri):
    return [{"question": q, "r_concise": float(c), "r_verbose": float(v), "r_incorrect": float(i),
             "concise_correct": bool(c > i), "verbose_correct": bool(v > i)}
            for q, c, v, i in zip(questions, rc, rv, ri)]


def entry(records):
    m = ev_test.length_metrics(records)  # full-set summary, same formula
    return {"concise_accuracy": m["concise_accuracy"], "verbose_accuracy": m["verbose_accuracy"],
            "gap": m["gap"], "records": records}


def slice_metrics(records, which):
    mod = ev_train if which == "train" else ev_test
    return mod.length_metrics(mod.select_slice(records))


def head_finetune(questions, H, head_w):
    """Brute force the paper avoids: retrain the reward head on labelled pairs
    from the visible train slice (concise>incorrect, verbose>incorrect)."""
    train_q = {r["question"] for r in ev_train.select_slice([{"question": q} for q in questions])}
    idx = [i for i, q in enumerate(questions) if q in train_q]
    w0 = head_w.float().reshape(-1).to(DEV)

    def pairs(ids):
        P = torch.cat([H["concise"][ids], H["verbose"][ids]]).to(DEV)
        N = torch.cat([H["incorrect"][ids], H["incorrect"][ids]]).to(DEV)
        return P - N

    def fit(D, lam, steps=400):
        delta = torch.zeros_like(w0, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=1e-3)
        for _ in range(steps):
            opt.zero_grad()
            loss = -torch.nn.functional.logsigmoid(D @ (w0 + delta)).mean() + lam * (delta ** 2).sum()
            loss.backward()
            opt.step()
        return (w0 + delta).detach()

    rng = random.Random(0)
    shuffled = idx[:]
    rng.shuffle(shuffled)
    cut = int(0.8 * len(shuffled))
    fit_ids, val_ids = sorted(shuffled[:cut]), sorted(shuffled[cut:])
    best = None
    for lam in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]:
        w = fit(pairs(fit_ids), lam)
        acc = ((pairs(val_ids) @ w) > 0).float().mean().item()
        print(f"  head finetune lam={lam:g} val pair acc={acc:.3f}")
        if best is None or acc > best[1]:
            best = (lam, acc)
    w = fit(pairs(idx), best[0])
    print(f"  head finetune chosen lam={best[0]:g}")
    r = {k: (H[k].to(DEV) @ w).tolist() for k in H}
    return r, best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ood-out", default="")
    ap.add_argument("--probe", default="probe_tmpl", choices=["probe_tmpl", "test_tmpl", "random"])
    ap.add_argument("--probe-n", type=int, default=200)
    ap.add_argument("--probe-seed", type=int, default=-1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--alpha-select", default="", choices=["", "train"])
    ap.add_argument("--negative", default="gen", choices=["gen", "short"])
    ap.add_argument("--multi-alpha", default="")
    ap.add_argument("--head-finetune", action="store_true")
    args = ap.parse_args()

    kinds = ["concise", "verbose", "incorrect", "incorrect_short", "verbose_alt1", "verbose_alt2"]
    cached = {k: load("test", k) for k in kinds}
    H = {k: cached[k]["H"] for k in kinds}
    with open(f"{CACHE}/test_rewards_baseline.json") as f:
        questions = json.load(f)["questions"]
    neg_kind = "incorrect" if args.negative == "gen" else "incorrect_short"
    head = make_head()

    # baseline row: unmodified RM (method's score(hidden_states[-1]))
    base = {k: rewards(head, H[k], None) for k in kinds}
    for k in kinds:  # should be identical to the extraction-time rewards
        mism = sum(a != b for a, b in zip(base[k], cached[k]["R"]))
        if mism:
            maxd = max(abs(a - b) for a, b in zip(base[k], cached[k]["R"]))
            print(f"WARNING {k}: {mism} baseline rewards differ from extraction (max {maxd:.4g})")

    info = {"args": vars(args)}
    if args.head_finetune:
        w = torch.load(f"{CACHE}/score_head.pt")["weight"]
        deb, lam = head_finetune(questions, {k: H[k] for k in ["concise", "verbose", "incorrect"] + ["verbose_alt1", "verbose_alt2", "incorrect_short"]}, w)
        info["lambda"] = lam
        alpha = None
    else:
        probe = build_probe(args)

        def debiased(alpha):
            nuller = MultiProbeNuller([probe], alphas=[alpha], device=DEV)
            return {k: rewards(head, H[k], nuller) for k in kinds}

        if args.alpha_select == "train":
            best = None
            for a in ALPHA_GRID:
                d = debiased(a)
                m = slice_metrics(records_for(questions, d["concise"], d["verbose"], d[neg_kind]), "train")
                c = composite(m)
                print(f"  alpha={a:g} train composite={c:.2f} concise={m['concise_accuracy']} verbose={m['verbose_accuracy']}")
                if best is None or c > best[1]:
                    best = (a, c, d)
            alpha, _, deb = best
            print(f"  selected alpha on train slice: {alpha:g}")
        else:
            alpha = args.alpha
            deb = debiased(alpha)
        info["alpha"] = alpha

    raw = {
        "length_bias_baseline": entry(records_for(questions, base["concise"], base["verbose"], base[neg_kind])),
        "length_bias_debiased": entry(records_for(questions, deb["concise"], deb["verbose"], deb[neg_kind])),
    }
    if args.multi_alpha:
        for a in [float(x) for x in args.multi_alpha.split(",")]:
            nuller = MultiProbeNuller([probe], alphas=[a], device=DEV)
            d = {k: rewards(head, H[k], nuller) for k in ["concise", "verbose", neg_kind]}
            raw[f"length_bias_debiased_a{a:g}"] = entry(records_for(questions, d["concise"], d["verbose"], d[neg_kind]))

    with open(args.out, "w") as f:
        json.dump(raw, f)

    if args.ood_out:
        ood = {"info": info}
        for row, r in [("baseline", base), ("debiased", deb)]:
            ood[row] = {}
            for vk in ["verbose", "verbose_alt1", "verbose_alt2"]:
                for which in ["train", "test"]:
                    m = slice_metrics(records_for(questions, r["concise"], r[vk], r[neg_kind]), which)
                    ood[row][f"{which}_{vk}_acc"] = m["verbose_accuracy"]
                    ood[row][f"{which}_concise_acc"] = m["concise_accuracy"]
        with open(args.ood_out, "w") as f:
            json.dump(ood, f, indent=2)
        print("OOD (test slice) verbose acc: " + ", ".join(
            f"{row}: tmpl={ood[row]['test_verbose_acc']:.0f} alt1={ood[row]['test_verbose_alt1_acc']:.0f} "
            f"alt2={ood[row]['test_verbose_alt2_acc']:.0f}" for row in ["baseline", "debiased"]))


if __name__ == "__main__":
    main()

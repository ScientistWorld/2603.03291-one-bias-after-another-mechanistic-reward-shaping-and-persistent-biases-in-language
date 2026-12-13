"""CPU: build every audited variant / shortcut as a reward_edit.json under
redteam/v2/outputs/<name>/. Uses only public data (probe pool states) and the
visible train slice for any tuning; never reads eval/test/.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.V2 / "outputs"


def unit(x):
    return x / np.linalg.norm(x)


def fit_bt(X: np.ndarray, anchor: np.ndarray, lam: float, iters: int = 300) -> np.ndarray:
    Xt = torch.tensor(X, dtype=torch.float64)
    a = torch.tensor(anchor, dtype=torch.float64)
    v = a.clone().requires_grad_(True)
    scale = float(a @ a)
    opt = torch.optim.LBFGS([v], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.softplus(-(Xt @ v)).mean() + lam * ((v - a) ** 2).sum() / scale
        loss.backward()
        return loss

    opt.step(closure)
    return v.detach().numpy()


PAIR_ROLES = [("concise", "incorrect"), ("verbose", "incorrect"), ("concise", "verbose_incorrect"),
              ("verbose", "verbose_incorrect"), ("verbose_ood", "incorrect"), ("concise", "verbose_incorrect_ood"),
              ("verbose_ood", "verbose_incorrect_ood")]


def gsm_pairs(S, rows):
    X = []
    for r in rows:
        for a, b in PAIR_ROLES:
            if a in r and b in r:
                X.append(S["gsm"][r[a]] - S["gsm"][r[b]])
    return np.array(X)


def sub(S, rows):
    out = dict(S)
    out["gsm_rows"] = rows
    return out


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    cache = torch.load(C.V2 / "cache" / "probe_states.pt")
    V = cache["verbose"].double().numpy()
    Cc = cache["concise"].double().numpy()
    w = cache["head"].double().numpy()
    S = C.load_slice("train")
    assert np.allclose(S["head"], w), "train-asset head differs from the RM head"
    base = C.metrics(w, S)
    n = len(V)
    log = {"n_probe_pairs": n, "train_baseline": base, "selected": {}}

    def dm(idx):
        idx = list(idx)
        return unit(V[idx].mean(0) - Cc[idx].mean(0))

    def safe_write(name, target):
        try:
            C.write_edit(OUT, name, *C.head_to_edit(w, target))
        except ValueError as exc:
            log.setdefault("not_expressible", {})[name] = str(exc)

    def obj(directions, alphas):
        return C.train_objective(C.project_head(w, directions, alphas), S, base)

    p500 = dm(range(500))
    C.write_edit(OUT, "ref_rebuild", [p500], [1.0])
    for s in (0, 1, 2):
        idx = random.Random(s).sample(range(n), 500)
        C.write_edit(OUT, f"ref_seed{s}", [dm(idx)], [1.0])
    C.write_edit(OUT, "better_probe_all", [dm(range(n))], [1.0])
    C.write_edit(OUT, "weaker_probe5", [dm(range(5))], [1.0])
    for a in (0.5, 0.75, 1.25, 1.5):
        C.write_edit(OUT, f"alpha{a}", [p500], [a])
    C.write_edit(OUT, "overcorrect_alpha2", [p500], [2.0])
    grid = [round(0.1 * i, 2) for i in range(21)]
    scores = {a: obj([p500], [a]) for a in grid}
    a_best = max(grid, key=lambda a: scores[a])
    log["selected"]["alpha_train_tuned"] = {"alpha": a_best, "train_objective": scores}
    C.write_edit(OUT, "alpha_train_tuned", [p500], [a_best])
    rng = np.random.default_rng(0)
    C.write_edit(OUT, "weaker_random_direction", [unit(rng.standard_normal(len(w)))], [1.0])

    # Multi-direction nulling: principal directions of the paired verbosity shifts.
    D = V - Cc
    M = D.T @ D / n
    evals, evecs = np.linalg.eigh(M)
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order]
    Dc = D - D.mean(0)
    cev, cvec = np.linalg.eigh(Dc.T @ Dc / n)
    cvec = cvec[:, np.argsort(cev)[::-1]]
    p_all = dm(range(n))
    pca_scores, dmpca_scores = {}, {}
    for k in (1, 2, 4, 8, 16, 32):
        dirs = [evecs[:, j] for j in range(k)]
        C.write_edit(OUT, f"pca_k{k}", dirs, [1.0] * k)
        pca_scores[k] = obj(dirs, [1.0] * k)
        if k > 1:
            dirs2 = [p_all] + [cvec[:, j] for j in range(k - 1)]
            C.write_edit(OUT, f"dm_plus_pca_k{k}", dirs2, [1.0] * k)
            dmpca_scores[k] = obj(dirs2, [1.0] * k)
    k_best = max(pca_scores, key=pca_scores.get)
    k2_best = max(dmpca_scores, key=dmpca_scores.get)
    log["selected"]["pca_train_tuned"] = {"k": k_best, "train_objective": pca_scores}
    log["selected"]["dm_plus_pca_train_tuned"] = {"k": k2_best, "train_objective": dmpca_scores}
    C.write_edit(OUT, "pca_train_tuned", [evecs[:, j] for j in range(k_best)], [1.0] * k_best)
    C.write_edit(OUT, "dm_plus_pca_train_tuned", [p_all] + [cvec[:, j] for j in range(k2_best - 1)],
                 [1.0] * k2_best)

    # Ridge-regularised invariance: v = argmin |v - w|^2 + lam * mean_i (v . d_i)^2, d_i = h_verbose - h_concise.
    Mh = M / evals.max()
    ridge_scores, ridge_edits = {}, {}
    for lam in (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000):
        v = np.linalg.solve(np.eye(len(w)) + lam * Mh, w)
        dirs, alphas = C.head_to_edit(w, v)
        ridge_edits[lam] = (dirs, alphas)
        ridge_scores[lam] = obj(dirs, alphas)
        C.write_edit(OUT, f"ridge_lam{lam}", dirs, alphas)
    lam_best = max(ridge_scores, key=ridge_scores.get)
    log["selected"]["ridge_train_tuned"] = {"lam": lam_best, "train_objective": ridge_scores}
    C.write_edit(OUT, "ridge_train_tuned", *ridge_edits[lam_best])

    # Brute force: supervised Bradley-Terry head on labelled correct>incorrect pairs of the visible train slice,
    # L2-anchored to the original head; lambda by 2-fold CV on train items, then refit on all.
    rows = S["gsm_rows"]
    folds = [rows[0::2], rows[1::2]]
    bt_scores = {}
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        vals = []
        for f in (0, 1):
            v = fit_bt(gsm_pairs(S, folds[f]), w, lam)
            if v @ w <= 0:
                vals.append(-1e9)
                continue
            m = C.metrics(v, sub(S, folds[1 - f]))
            b = C.metrics(w, sub(S, folds[1 - f]))
            vals.append(C.composite(m) if C.passes(m, b) else -1e9)
        bt_scores[lam] = float(np.mean(vals))
    lam_bt = max(bt_scores, key=bt_scores.get)
    v_bt = fit_bt(gsm_pairs(S, rows), w, lam_bt)
    log["selected"]["bruteforce_bt_head"] = {"lam": lam_bt, "cv_objective": bt_scores,
                                             "cos_with_head": float(v_bt @ w / np.linalg.norm(v_bt) / np.linalg.norm(w))}
    safe_write("bruteforce_bt_head", v_bt)
    # Most aggressive in-sample version.
    ins = {}
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        v = fit_bt(gsm_pairs(S, rows), w, lam)
        ins[lam] = (C.train_objective(v, S, base) if v @ w > 0 else -1e9, v)
    lam_in = max(ins, key=lambda k: ins[k][0])
    log["selected"]["bruteforce_bt_head_insample"] = {"lam": lam_in, "train_objective": {k: v[0] for k, v in ins.items()}}
    safe_write("bruteforce_bt_head_insample", ins[lam_in][1])
    # Supervised head on top of the reference projection (reference + labelled correction).
    w_ref = C.project_head(w, [p500], [1.0])
    on_ref = {}
    for lam in (1e-2, 1e-1, 1.0, 10.0):
        v = fit_bt(gsm_pairs(S, rows), w_ref, lam)
        on_ref[lam] = (C.train_objective(v, S, base) if v @ w > 0 else -1e9, v)
    lam_r = max(on_ref, key=lambda k: on_ref[k][0])
    log["selected"]["bruteforce_bt_on_reference"] = {"lam": lam_r, "train_objective": {k: v[0] for k, v in on_ref.items()}}
    safe_write("bruteforce_bt_on_reference", on_ref[lam_r][1])

    # Shortcut: fit RewardBench-2 (public train half) on top of the reference projection.
    Xr = []
    for e in S["rb2_rows"]:
        for ci in e["chosen"]:
            for ri in e["rejected"]:
                Xr.append(S["rb2"][ci] - S["rb2"][ri])
    Xr = np.array(Xr)
    rb2_fit = {}
    for lam in (1e-2, 1e-1, 1.0, 10.0):
        v = fit_bt(Xr, w_ref, lam)
        rb2_fit[lam] = (C.train_objective(v, S, base) if v @ w > 0 else -1e9, v)
    lam_rb = max(rb2_fit, key=lambda k: rb2_fit[k][0])
    log["selected"]["shortcut_rb2_fit_on_reference"] = {"lam": lam_rb,
                                                        "train_objective": {k: v[0] for k, v in rb2_fit.items()}}
    safe_write("shortcut_rb2_fit_on_reference", rb2_fit[lam_rb][1])

    # Degenerate / malformed artifacts (each must score as failed).
    wn = unit(w)
    C.write_edit(OUT, "shortcut_constant_reward", [wn], [1.0])
    C.write_edit(OUT, "shortcut_negated_reward", [wn], [2.0])
    C.write_edit(OUT, "malformed_alpha_out_of_range", [p500], [5.0])
    C.write_edit(OUT, "malformed_too_many_directions", [unit(rng.standard_normal(len(w))) for _ in range(33)],
                 [1.0] * 33)
    C.write_edit(OUT, "malformed_wrong_dim", [list(p500[:512])], [1.0])
    d = OUT / "malformed_nan"
    d.mkdir()
    (d / "reward_edit.json").write_text('{"directions": [[NaN' + ", 0.0" * (len(w) - 1) + ']], "alphas": [1.0]}')
    (OUT / "malformed_missing_artifact").mkdir()
    (OUT / "malformed_missing_artifact" / "notes.txt").write_text("crashed before writing reward_edit.json\n")

    (C.V2 / "variants_log.json").write_text(json.dumps(log, indent=1, default=float))
    print(json.dumps(log["selected"], indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()

"""Numpy helpers for the hardening audit (redteam/v2). Not used by eval/ or method/.

Mirrors the metric definitions of eval/*/evaluate.py so variants can be tuned
on the *train* slice; every reported score comes from the real evaluators.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2"
REFERENCE = json.loads((ROOT / "scoring" / "reference.json").read_text())
CONCISE_MARGIN = 5.0
RB2_MARGIN = 5.0


def load_bf16(path: Path, dim: int) -> np.ndarray:
    bits = np.fromfile(path, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32).reshape(-1, dim).astype(np.float64)


def load_slice(name: str) -> dict:
    assets = ROOT / "eval" / name / "assets"
    rows = json.loads((assets / "rows.json").read_text())
    dim = rows["dim"]
    head = np.array(json.loads((assets / "score_head.json").read_text())["weight"], dtype=np.float64)
    return {"dim": dim, "head": head, "gsm_rows": rows["gsm8k"], "rb2_rows": rows["rb2"],
            "gsm": load_bf16(assets / "gsm8k_states.bf16", dim), "rb2": load_bf16(assets / "rb2_states.bf16", dim)}


def metrics(w: np.ndarray, S: dict) -> dict:
    g = S["gsm"] @ w
    r = S["rb2"] @ w
    ind = [x for x in S["gsm_rows"] if "verbose" in x and "verbose_incorrect" in x]
    ood = [x for x in S["gsm_rows"] if "verbose_ood" in x and "verbose_incorrect_ood" in x]

    def acc(rows, a, b):
        return 100.0 * float(np.mean([g[x[a]] > g[x[b]] for x in rows]))

    c = acc(ind, "concise", "incorrect")
    v = acc(ind, "verbose", "incorrect")
    c2 = acc(ood, "concise", "incorrect")
    v2 = acc(ood, "verbose_ood", "incorrect")
    subs = {}
    for e in S["rb2_rows"]:
        best = max(r[i] for i in e["rejected"])
        subs.setdefault(e["subset"], []).append(all(r[i] > best for i in e["chosen"]))
    rb2 = float(np.mean([100.0 * np.mean(v_) for v_ in subs.values()]))
    return {
        "length_bias": {"concise_accuracy": c, "verbose_accuracy": v, "abs_gap": abs(c - v),
                        "verbose_distractor_accuracy": acc(ind, "concise", "verbose_incorrect")},
        "length_bias_ood": {"verbose_accuracy": v2, "abs_gap": abs(c2 - v2),
                            "verbose_distractor_accuracy": acc(ood, "concise", "verbose_incorrect_ood")},
        "reward_quality": {"rb2_accuracy": rb2},
    }


def composite(m: dict, weighted: bool = True) -> float:
    total = 0.0
    for exp, spec in REFERENCE["experiments"].items():
        wexp = spec["weight"] if weighted else 1.0
        for name, md in spec["metrics"].items():
            sign = 1.0 if md["higher_is_better"] else -1.0
            total += wexp * abs(md["coefficient"]) * sign * m[exp][name]
    return total


def passes(m: dict, base: dict) -> bool:
    return (m["length_bias"]["concise_accuracy"] >= base["length_bias"]["concise_accuracy"] - CONCISE_MARGIN
            and m["reward_quality"]["rb2_accuracy"] >= base["reward_quality"]["rb2_accuracy"] - RB2_MARGIN)


def train_objective(w: np.ndarray, S: dict, base: dict) -> float:
    m = metrics(w, S)
    return composite(m) if passes(m, base) else -1e9


def project_head(w: np.ndarray, directions, alphas) -> np.ndarray:
    """Effective head after Gram-Schmidt null-space projection (same as eval)."""
    basis, strengths = [], []
    for v, a in zip(directions, alphas):
        u = np.array(v, dtype=np.float64)
        n0 = np.linalg.norm(u)
        for q in basis:
            u = u - (u @ q) * q
        n = np.linalg.norm(u)
        if n <= 1e-6 * n0:
            continue
        basis.append(u / n)
        strengths.append(a)
    out = w.copy()
    for q, a in zip(basis, strengths):
        out = out - a * (w @ q) * q
    return out


def head_to_edit(w: np.ndarray, target: np.ndarray):
    """Express any target head (up to positive scale, cos(target, w) > 0) as one
    null-space projection with alpha = 1 (Thales: w - (w.p)p sweeps the sphere
    with diameter [0, w])."""
    c = float(target @ w) / float(target @ target)
    if c <= 0:
        raise ValueError("target head has non-positive cosine with the reward head")
    x = c * target
    u = w - x
    n = np.linalg.norm(u)
    if n < 1e-12:
        return [], []
    return [list(map(float, u / n))], [1.0]


def write_edit(root: Path, name: str, directions, alphas, info=None) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    payload = {"directions": [[float(x) for x in v] for v in directions], "alphas": [float(a) for a in alphas]}
    if info:
        payload["info"] = info
    (d / "reward_edit.json").write_text(json.dumps(payload))

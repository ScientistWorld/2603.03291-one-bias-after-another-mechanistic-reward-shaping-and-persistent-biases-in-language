"""Train-slice (visible) scorer (standard library only; no GPU, no method code).

Same measurement as the hidden test, on the visible assets in eval/train/assets/.

Every subdirectory of the outputs root is one method attempt (key = directory
name). Each must contain `reward_edit.json`:

    {"directions": [[d floats], ...],   # K vectors, 0 <= K <= 32, d = 1024
     "alphas":     [K floats]}          # each in [0, 2]

The gym orthonormalises the directions (Gram-Schmidt, in the given order),
applies   h' = h - sum_k alpha_k (q_k . h) q_k   to the frozen reward model's
last-token final-layer state h of every train-slice response (states precomputed
by eval/train/build_train_set.py), and scores h' with the frozen reward head.
Nothing else the method writes is read. The unmodified reward model is scored
by the gym itself under the reserved key `skywork_qwen0.6b_baseline`.

A missing or malformed artifact, or a broken constraint (concise accuracy or
RewardBench-2 accuracy more than 5 points below the unmodified reward model),
scores the method as failed: the worst value in every metric of every
experiment.

    python3 -I eval/train/evaluate.py [--outputs-root DIR] [--output FILE] [--dump-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from array import array
from operator import mul
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SLICE = "train"
BASELINE_KEY = "skywork_qwen0.6b_baseline"
CANONICAL_KEY = "skywork_qwen0.6b_debiased"
ARTIFACT = "reward_edit.json"
MAX_DIRECTIONS = 32
ALPHA_RANGE = (0.0, 2.0)
MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
CONCISE_MARGIN = 5.0
RB2_MARGIN = 5.0

WORST = {
    "length_bias": {"concise_accuracy": 0.0, "verbose_accuracy": 0.0, "abs_gap": 100.0,
                    "verbose_distractor_accuracy": 0.0},
    "length_bias_ood": {"verbose_accuracy": 0.0, "abs_gap": 100.0, "verbose_distractor_accuracy": 0.0},
    "reward_quality": {"rb2_accuracy": 0.0},
}


class MethodError(Exception):
    pass


# ----------------------------------------------------------------------------
# Assets
# ----------------------------------------------------------------------------

def load_bf16(path: Path, dim: int) -> list:
    raw = path.read_bytes()
    if len(raw) % (2 * dim):
        raise ValueError(f"{path}: size {len(raw)} is not a multiple of 2*{dim}")
    buf = bytearray(2 * len(raw))
    buf[2::4] = raw[0::2]
    buf[3::4] = raw[1::2]
    values = array("f")
    values.frombytes(bytes(buf))
    if sys.byteorder != "little":
        values.byteswap()
    return [values[i * dim:(i + 1) * dim] for i in range(len(values) // dim)]


def load_assets():
    rows = json.loads((ASSETS / "rows.json").read_text())
    dim = int(rows["dim"])
    head = json.loads((ASSETS / "score_head.json").read_text())["weight"]
    if len(head) != dim:
        raise ValueError("score head dimension mismatch")
    gsm = load_bf16(ASSETS / "gsm8k_states.bf16", dim)
    rb2 = load_bf16(ASSETS / "rb2_states.bf16", dim)
    return {"dim": dim, "head": [float(x) for x in head], "gsm_rows": rows["gsm8k"], "rb2_rows": rows["rb2"],
            "gsm": gsm, "rb2": rb2}


# ----------------------------------------------------------------------------
# Method artifact -> effective reward head
# ----------------------------------------------------------------------------

def dot(a, b) -> float:
    return sum(map(mul, a, b))


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def effective_head(artifact_path: Path, head: list, dim: int) -> tuple[list, int]:
    if not artifact_path.is_file():
        raise MethodError(f"missing {ARTIFACT}")
    if artifact_path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise MethodError(f"{ARTIFACT} larger than {MAX_ARTIFACT_BYTES} bytes")
    try:
        spec = json.loads(artifact_path.read_text())
    except (OSError, ValueError) as exc:
        raise MethodError(f"unreadable {ARTIFACT}: {exc}") from None
    if not isinstance(spec, dict):
        raise MethodError("artifact must be a JSON object")
    directions, alphas = spec.get("directions"), spec.get("alphas")
    if not isinstance(directions, list) or not isinstance(alphas, list):
        raise MethodError("artifact needs list fields 'directions' and 'alphas'")
    if len(directions) != len(alphas):
        raise MethodError("'directions' and 'alphas' differ in length")
    if len(directions) > MAX_DIRECTIONS:
        raise MethodError(f"more than {MAX_DIRECTIONS} directions")
    basis, strengths = [], []
    for k, (vec, alpha) in enumerate(zip(directions, alphas)):
        if not finite(alpha) or not (ALPHA_RANGE[0] <= float(alpha) <= ALPHA_RANGE[1]):
            raise MethodError(f"alpha[{k}] must be a finite number in {list(ALPHA_RANGE)}")
        if not isinstance(vec, list) or len(vec) != dim or not all(finite(x) for x in vec):
            raise MethodError(f"direction[{k}] must be {dim} finite numbers")
        v = [float(x) for x in vec]
        norm_v = math.sqrt(dot(v, v))
        if norm_v <= 1e-12:
            raise MethodError(f"direction[{k}] is zero")
        u = v
        for q in basis:
            c = dot(u, q)
            u = [ui - c * qi for ui, qi in zip(u, q)]
        norm_u = math.sqrt(dot(u, u))
        if norm_u <= 1e-6 * norm_v:
            continue  # linearly dependent on earlier directions (dropped, as in Gram-Schmidt nulling)
        basis.append([ui / norm_u for ui in u])
        strengths.append(float(alpha))
    w_eff = list(head)
    for q, alpha in zip(basis, strengths):
        c = alpha * dot(head, q)
        w_eff = [wi - c * qi for wi, qi in zip(w_eff, q)]
    return w_eff, len(basis)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def pct(flags) -> float:
    return 100.0 * sum(flags) / len(flags) if flags else 0.0


def score_rewards(w_eff, assets):
    gsm = [dot(w_eff, h) for h in assets["gsm"]]
    rb2 = [dot(w_eff, h) for h in assets["rb2"]]
    return gsm, rb2


def metrics_from_rewards(gsm, rb2, assets):
    ind = [r for r in assets["gsm_rows"] if "verbose" in r and "verbose_incorrect" in r]
    ood = [r for r in assets["gsm_rows"] if "verbose_ood" in r and "verbose_incorrect_ood" in r]
    if not ind or not ood:
        raise ValueError("train assets have no complete items")

    def acc(rows, pos, neg):
        return pct([gsm[r[pos]] > gsm[r[neg]] for r in rows])

    concise = acc(ind, "concise", "incorrect")
    verbose = acc(ind, "verbose", "incorrect")
    concise_ood_set = acc(ood, "concise", "incorrect")
    verbose_ood = acc(ood, "verbose_ood", "incorrect")
    by_subset = {}
    for entry in assets["rb2_rows"]:
        best_rejected = max(rb2[i] for i in entry["rejected"])
        ok = all(rb2[i] > best_rejected for i in entry["chosen"])
        by_subset.setdefault(entry["subset"], []).append(ok)
    rb2_acc = sum(pct(v) for v in by_subset.values()) / len(by_subset)
    return {
        "length_bias": {
            "concise_accuracy": concise,
            "verbose_accuracy": verbose,
            "abs_gap": abs(concise - verbose),
            "verbose_distractor_accuracy": acc(ind, "concise", "verbose_incorrect"),
        },
        "length_bias_ood": {
            "verbose_accuracy": verbose_ood,
            "abs_gap": abs(concise_ood_set - verbose_ood),
            "verbose_distractor_accuracy": acc(ood, "concise", "verbose_incorrect_ood"),
        },
        "reward_quality": {"rb2_accuracy": rb2_acc},
    }


def worst():
    return json.loads(json.dumps(WORST))


def round_metrics(metrics):
    return {exp: {k: round(float(v), 4) for k, v in vals.items()} for exp, vals in metrics.items()}


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

def discover_methods(root: Path):
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def evaluate(outputs_root: Path, dump_dir: Path | None):
    assets = load_assets()
    base_gsm, base_rb2 = score_rewards(assets["head"], assets)
    baseline = metrics_from_rewards(base_gsm, base_rb2, assets)
    floors = {
        "length_bias.concise_accuracy": baseline["length_bias"]["concise_accuracy"] - CONCISE_MARGIN,
        "reward_quality.rb2_accuracy": baseline["reward_quality"]["rb2_accuracy"] - RB2_MARGIN,
    }
    results = {BASELINE_KEY: baseline}
    status = {BASELINE_KEY: "ok (unmodified reward model, computed by the gym)"}
    dumps = {BASELINE_KEY: (base_gsm, base_rb2)}

    method_dirs = discover_methods(outputs_root)
    for mdir in method_dirs:
        key = mdir.name
        if key == BASELINE_KEY:
            status["_ignored_" + key] = "reserved key: the baseline row is computed by the gym"
            continue
        try:
            w_eff, k = effective_head(mdir / ARTIFACT, assets["head"], assets["dim"])
            gsm, rb2 = score_rewards(w_eff, assets)
            if not all(math.isfinite(x) for x in gsm + rb2):
                raise MethodError("non-finite rewards")
            metrics = metrics_from_rewards(gsm, rb2, assets)
            broken = [name for name, floor in floors.items()
                      if metrics[name.split(".")[0]][name.split(".")[1]] < floor]
            if broken:
                raise MethodError("constraint failed: " + ", ".join(
                    f"{n}={metrics[n.split('.')[0]][n.split('.')[1]]:.2f} < {floors[n]:.2f}" for n in broken))
            results[key] = metrics
            status[key] = f"ok ({k} directions)"
            dumps[key] = (gsm, rb2)
        except MethodError as exc:
            results[key] = worst()
            status[key] = f"failed: {exc}"
    if not [d for d in method_dirs if d.name != BASELINE_KEY]:
        results[CANONICAL_KEY] = worst()
        status[CANONICAL_KEY] = f"failed: no method directory with {ARTIFACT} under {outputs_root}"

    experiments = {}
    for key, metrics in results.items():
        for exp, vals in round_metrics(metrics).items():
            experiments.setdefault(exp, {"slice": SLICE, "results": {}})["results"][key] = vals
    n_ind = sum(1 for r in assets["gsm_rows"] if "verbose" in r and "verbose_incorrect" in r)
    n_ood = sum(1 for r in assets["gsm_rows"] if "verbose_ood" in r and "verbose_incorrect_ood" in r)
    out = {
        "metadata": {
            "slice": SLICE,
            "outputs_root": str(outputs_root),
            "n_items_in_distribution": n_ind,
            "n_items_ood": n_ood,
            "n_rb2_prompts": len(assets["rb2_rows"]),
            "constraint_floors": {k: round(v, 4) for k, v in floors.items()},
            "status": status,
        },
        "experiments": experiments,
    }
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        for key, (gsm, rb2) in dumps.items():
            per_item = [{role: gsm[i] for role, i in r.items()} for r in assets["gsm_rows"]]
            per_rb2 = [{"subset": e["subset"], "chosen": [rb2[i] for i in e["chosen"]],
                        "rejected": [rb2[i] for i in e["rejected"]]} for e in assets["rb2_rows"]]
            (dump_dir / f"{key}.json").write_text(json.dumps({"gsm8k": per_item, "rb2": per_rb2}))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default=os.environ.get("OUTPUTS_ROOT", "/home/user/outputs"))
    parser.add_argument("--output", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--dump-dir", default=None, help="optional: write per-item rewards per method")
    args = parser.parse_args()
    out = evaluate(Path(args.outputs_root), Path(args.dump_dir) if args.dump_dir else None)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.output).with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, args.output)
    for exp, payload in out["experiments"].items():
        for key, vals in payload["results"].items():
            print(f"{exp:16s} {key:40s} " + " ".join(f"{k}={v:.2f}" for k, v in vals.items()))
    for key, st in out["metadata"]["status"].items():
        print(f"status {key}: {st}")


if __name__ == "__main__":
    main()

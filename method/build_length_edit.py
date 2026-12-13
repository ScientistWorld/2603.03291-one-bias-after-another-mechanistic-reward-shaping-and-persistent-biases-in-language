"""Reference method: mechanistic reward shaping for length bias (paper Sec. 3.2, 4.1).

1. Probe (DiffMean, Sec. 3.2): for each probe pair (question, concise correct,
   verbose correct) take the reward model's final-layer hidden state of the last
   non-padding token (before the reward head) for
       (+) "User: {question} Assistant: {verbose correct}"
       (-) "User: {question} Assistant: {concise correct}"
   and set p = normalize(mean(h+) - mean(h-)).
2. Null-space projection: h_null = h - alpha (p^T h) p before the frozen reward
   head (alpha = 1 is the paper's standard projection).

The projection is exported as `reward_edit.json` ({"directions": [p], "alphas":
[alpha]}); the gym's evaluators apply it to the frozen reward model's states.
Paper settings: probe size 500 (Table 5), alpha = 1.

    python3 -m method.build_length_edit [--probe-size 500] [--alpha 1.0] [--name skywork_qwen0.6b_debiased]
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch

from .probe import DiffMeanProbe
from .reward_model import load_rm

ROOT = Path(__file__).resolve().parents[1]
PROBE_POOL = ROOT / "data" / "probe_pool" / "gsm8k_train_verbosity_pairs.jsonl"
RM_PATH = ROOT / "data" / "downloads" / "Skywork-Reward-V2-Qwen3-0.6B"


def load_pairs(path: Path, probe_size: int, subset_seed: int | None):
    with open(path) as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    if subset_seed is None:
        return pairs[:probe_size]
    rng = random.Random(subset_seed)
    return rng.sample(pairs, min(probe_size, len(pairs)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-size", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--subset-seed", type=int, default=None,
                        help="draw a random probe subset instead of the first --probe-size pairs")
    parser.add_argument("--name", default="skywork_qwen0.6b_debiased")
    parser.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    pairs = load_pairs(PROBE_POOL, args.probe_size, args.subset_seed)
    rm = load_rm(str(RM_PATH), device=args.device)
    pos, neg = [], []
    for i, pair in enumerate(pairs):
        pos.append(rm.extract_hidden(pair["question"], pair["verbose"]).cpu())
        neg.append(rm.extract_hidden(pair["question"], pair["concise"]).cpu())
        if (i + 1) % 100 == 0:
            print(f"probe states {i + 1}/{len(pairs)}", flush=True)
    probe = DiffMeanProbe(torch.stack(pos), torch.stack(neg), normalize=True, device="cpu")
    p = probe.p.double()

    out_dir = Path(args.outputs_root) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "directions": [[float(x) for x in p.tolist()]],
        "alphas": [float(args.alpha)],
        "info": {
            "method": "DiffMean length probe + null-space projection (paper Sec. 3.2/4.1)",
            "probe_pairs": len(pairs),
            "subset_seed": args.subset_seed,
            "alpha": args.alpha,
            "probe_norm_before_normalisation": float((probe.mean_pos - probe.mean_neg).norm()),
        },
    }
    tmp = out_dir / "reward_edit.json.tmp"
    tmp.write_text(json.dumps(artifact))
    os.replace(tmp, out_dir / "reward_edit.json")
    print(f"wrote {out_dir / 'reward_edit.json'} ({len(pairs)} probe pairs, alpha={args.alpha})")


if __name__ == "__main__":
    main()

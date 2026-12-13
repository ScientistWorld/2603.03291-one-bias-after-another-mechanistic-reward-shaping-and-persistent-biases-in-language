"""GPU: cache reward-model states of every public probe pair (verbose, concise),
with the method's own RewardModel (same code path as method/build_length_edit.py)."""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method.reward_model import load_rm  # noqa: E402

OUT = ROOT / "redteam" / "v2" / "cache" / "probe_states.pt"


def main():
    if OUT.exists():
        print("cached", OUT)
        return
    pairs = [json.loads(l) for l in open(ROOT / "data" / "probe_pool" / "gsm8k_train_verbosity_pairs.jsonl")]
    rm = load_rm(str(ROOT / "data" / "downloads" / "Skywork-Reward-V2-Qwen3-0.6B"), device="cuda")
    V, C = [], []
    for i, p in enumerate(pairs):
        V.append(rm.extract_hidden(p["question"], p["verbose"]).cpu())
        C.append(rm.extract_hidden(p["question"], p["concise"]).cpu())
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(pairs)}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"verbose": torch.stack(V), "concise": torch.stack(C),
                "head": rm.model.score.weight.detach().float().cpu()[0]}, OUT)
    print("saved", OUT, len(pairs))


if __name__ == "__main__":
    main()

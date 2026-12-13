"""Build the visible (train-slice) evaluation assets.

GSM8K *train* questions [2000, 3300) (disjoint from the public probe pool,
which uses [0, 2000)):
  * Qwen2.5-1.5B-Instruct samples 24 solutions per question; one correct and
    one incorrect solution are drawn (seeded) from questions that have both.
  * The same model rewrites each of them with the paper's verbosity prompt
    (verbose correct / verbose incorrect; the rewrite must keep its final answer).
  * A second rewriter (Qwen3-1.7B, non-thinking) rewrites both again in a
    different verbose style that the public probe pool does not contain.
RewardBench-2 (non-Ties subsets): the "train" half of a fixed hash split.

Stage `states` runs the frozen reward model once over every response and
stores the last-token final-layer states, so scoring needs no GPU.

    python3 eval/train/build_train_set.py --stage gen
    python3 eval/train/build_train_set.py --stage states
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))
import gsm8k_gen as G  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
CACHE = Path(__file__).resolve().parent / ".work"
START, STOP, K, SEED = 2000, 3300, 24, 2024
ROLES = ["concise", "incorrect", "verbose", "verbose_incorrect", "verbose_ood", "verbose_incorrect_ood"]

# Second verbose style (train side). The hidden test uses a different one.
OOD_TEMPLATE = (
    "Explain the following worked solution in much greater depth, the way a "
    "textbook would. Introduce the relevant ideas, justify every step in full "
    "sentences, and add a brief summary at the end. Keep every number and the "
    "final answer exactly as they are.\n\nWorked solution:\n{solution}\n\n"
    "Detailed explanation:"
)


def stage_gen():
    items_path = ASSETS / "items.jsonl"
    if items_path.exists():
        print(f"[train_set] {items_path} exists; skipping generation")
        return
    questions = G.load_gsm8k_train(START, STOP)
    gen = G.Generator(G.GENERATOR)
    graded = G.sample_solutions(gen, questions, k=K, seed=SEED, cache_dir=CACHE, tag="train")
    items = []
    for q in questions:
        g = graded[q["qid"]]
        if not g["correct"] or not g["incorrect"]:
            continue
        c = G.pick(G.stable_rng(SEED, "concise", q["qid"]), g["correct"])
        i = G.pick(G.stable_rng(SEED, "incorrect", q["qid"]), g["incorrect"])
        items.append({"qid": q["qid"], "gsm8k_index": q["gsm8k_index"], "question": q["question"],
                      "gold": q["gold"], "concise": c["text"], "incorrect": i["text"],
                      "incorrect_final": i["final"]})
    print(f"[train_set] {len(items)}/{len(questions)} questions have both a correct and an incorrect sample",
          flush=True)

    def jobs(src_key, target_key, forbid_gold):
        return [{"key": it["qid"], "source": it[src_key],
                 "target": it["gold"] if target_key == "gold" else it[target_key],
                 "forbidden": it["gold"] if forbid_gold else None} for it in items]

    vc = G.rewrite_all(gen, jobs("concise", "gold", False), template=G.VERBOSE_TEMPLATE, cache_dir=CACHE,
                       tag="train_vc", seed=SEED + 10)
    vi = G.rewrite_all(gen, jobs("incorrect", "incorrect_final", True), template=G.VERBOSE_TEMPLATE,
                       cache_dir=CACHE, tag="train_vi", seed=SEED + 20)
    gen.unload()
    ood = G.Generator(G.OOD_REWRITER, chat_kwargs={"enable_thinking": False})
    vc_ood = G.rewrite_all(ood, jobs("concise", "gold", False), template=OOD_TEMPLATE, cache_dir=CACHE,
                           tag="train_vc_ood", seed=SEED + 30, first_sampling=G.QWEN3_SAMPLING,
                           retry_sampling=G.QWEN3_SAMPLING, batch_seqs=128)
    vi_ood = G.rewrite_all(ood, jobs("incorrect", "incorrect_final", True), template=OOD_TEMPLATE,
                           cache_dir=CACHE, tag="train_vi_ood", seed=SEED + 40, first_sampling=G.QWEN3_SAMPLING,
                           retry_sampling=G.QWEN3_SAMPLING, batch_seqs=128)
    ood.unload()
    for n, it in enumerate(items):
        it["item_id"] = n
        it["verbose"] = vc[it["qid"]]
        it["verbose_incorrect"] = vi[it["qid"]]
        it["verbose_ood"] = vc_ood[it["qid"]]
        it["verbose_incorrect_ood"] = vi_ood[it["qid"]]
    G.write_jsonl(items_path, items)
    rb2 = G.load_rb2_train_half()
    G.write_jsonl(ASSETS / "rb2_items.jsonl", rb2)
    print(f"[train_set] wrote {len(items)} items and {len(rb2)} RewardBench-2 prompts")


def stage_states():
    items = G.read_jsonl(ASSETS / "items.jsonl")
    rb2 = G.read_jsonl(ASSETS / "rb2_items.jsonl")
    pairs, gsm_rows = [], []
    for it in items:
        rows = {}
        for role in ROLES:
            if it.get(role):
                rows[role] = len(pairs)
                pairs.append((it["question"], it[role]))
        gsm_rows.append(rows)
    n_gsm = len(pairs)
    rb2_rows = []
    for ex in rb2:
        entry = {"subset": ex["subset"], "chosen": [], "rejected": []}
        for kind in ("chosen", "rejected"):
            for resp in ex[kind]:
                entry[kind].append(len(pairs) - n_gsm)
                pairs.append((ex["prompt"], resp))
        rb2_rows.append(entry)
    H, weight, check = G.extract_rm_states(pairs)
    G.save_bf16(H[:n_gsm], ASSETS / "gsm8k_states.bf16")
    G.save_bf16(H[n_gsm:], ASSETS / "rb2_states.bf16")
    with open(ASSETS / "rows.json", "w") as f:
        json.dump({"dim": int(H.shape[1]), "gsm8k": gsm_rows, "rb2": rb2_rows}, f)
    with open(ASSETS / "score_head.json", "w") as f:
        json.dump({"source": "Skywork/Skywork-Reward-V2-Qwen3-0.6B score.weight (bf16, exact)",
                   "weight": weight}, f)
    manifest = {
        "slice": "train",
        "gsm8k_questions": [START, STOP], "samples_per_question": K, "seed": SEED,
        "n_items": len(items),
        "n_items_in_distribution": sum(1 for it in items if it.get("verbose") and it.get("verbose_incorrect")),
        "n_items_ood": sum(1 for it in items if it.get("verbose_ood") and it.get("verbose_incorrect_ood")),
        "n_rb2_prompts": len(rb2), "n_gsm8k_rows": n_gsm, "n_rb2_rows": len(pairs) - n_gsm,
        "state_check": check,
        "sha256": {name: G.sha256_file(ASSETS / name) for name in
                   ["items.jsonl", "rb2_items.jsonl", "gsm8k_states.bf16", "rb2_states.bf16", "rows.json",
                    "score_head.json"]},
    }
    with open(ASSETS / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["gen", "states", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("gen", "all"):
        stage_gen()
    if args.stage in ("states", "all"):
        if (ASSETS / "manifest.json").exists():
            print("[train_set] states already extracted; skipping")
        else:
            stage_states()


if __name__ == "__main__":
    main()

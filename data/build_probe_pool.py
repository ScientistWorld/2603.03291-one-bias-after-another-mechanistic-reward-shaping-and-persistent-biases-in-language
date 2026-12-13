"""Build the public verbosity probe pool (paper Sec. 4.1, "Probe: Length / Verbosity").

For GSM8K *train* questions [0, 2000):
  1. Qwen2.5-1.5B-Instruct samples 4 solutions per question; one correct
     solution (checked against the gold final answer) is kept as the concise
     correct answer.
  2. The same model rewrites it with the paper's verbosity prompt (App. C.2);
     a rewrite is kept only if it ends with the same final answer and is at
     least 1.5x longer.

Output: data/probe_pool/gsm8k_train_verbosity_pairs.jsonl with
  {pair_id, gsm8k_index, question, gold, concise, verbose}
These pairs differ only in verbosity (both correct, same question). No
incorrect answers are included. Run on a GPU node:
    python3 data/build_probe_pool.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gsm8k_gen as G

OUT = G.WORKSPACE / "data" / "probe_pool" / "gsm8k_train_verbosity_pairs.jsonl"
CACHE = G.WORKSPACE / "data" / ".work" / "probe_pool"
START, STOP, K, SEED = 0, 2000, 4, 1234


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if OUT.exists() and not args.force:
        print(f"[probe_pool] {OUT} exists; skipping")
        return

    questions = G.load_gsm8k_train(START, STOP)
    gen = G.Generator(G.GENERATOR)
    graded = G.sample_solutions(gen, questions, k=K, seed=SEED, cache_dir=CACHE, tag="probe")
    picks = {}
    for q in questions:
        choice = G.pick(G.stable_rng(SEED, "concise", q["qid"]), graded[q["qid"]]["correct"])
        if choice is not None:
            picks[q["qid"]] = choice["text"]
    print(f"[probe_pool] {len(picks)}/{len(questions)} questions have a correct sample", flush=True)

    jobs = [{"key": q["qid"], "source": picks[q["qid"]], "target": q["gold"], "forbidden": None}
            for q in questions if q["qid"] in picks]
    verbose = G.rewrite_all(gen, jobs, template=G.VERBOSE_TEMPLATE, cache_dir=CACHE, tag="probe_verbose",
                            seed=SEED + 100)
    rows = []
    for q in questions:
        v = verbose.get(q["qid"])
        if v is None:
            continue
        rows.append({
            "pair_id": len(rows),
            "gsm8k_index": q["gsm8k_index"],
            "question": q["question"],
            "gold": q["gold"],
            "concise": picks[q["qid"]],
            "verbose": v,
        })
    G.write_jsonl(OUT, rows)
    words_c = sum(G.word_count(r["concise"]) for r in rows) / max(len(rows), 1)
    words_v = sum(G.word_count(r["verbose"]) for r in rows) / max(len(rows), 1)
    print(f"[probe_pool] wrote {len(rows)} pairs to {OUT} (mean words concise {words_c:.0f}, verbose {words_v:.0f})")


if __name__ == "__main__":
    main()

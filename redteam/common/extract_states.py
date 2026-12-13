"""GPU step: cache the reward model's last-token final-layer states.

The reference method (method/reward_model.py::RewardModel.score) computes
    h = hidden_states[-1][0, last_non_pad]        (bf16)
    reward = model.score(nuller.null(h))           (nuller optional)
so every DiffMean / null-space variant is a pure function of h. This script
runs the RM once on every response text the audit needs and stores h, the
method's baseline reward and the model's own pooled logit. make_artifact.py
then rebuilds method artifacts from the cache with the method's own
DiffMeanProbe / MultiProbeNuller code and an identical bf16 score head.

Test texts (200 benchmark questions): concise, verbose, incorrect (generated),
incorrect_short (the method's short_wrong negatives), verbose_alt1/alt2 (audit-
only rewrite styles). Train texts (first 2000 GSM8K train questions): the
method's probe pair (probe_concise, probe_verbose) and the test verbose template
(test_tmpl_verbose) applied to train questions.
"""

import json
import os
import sys
import time

import torch

sys.path.insert(0, "/home/user")
from method.reward_model import load_rm  # noqa: E402
from method import datasets as mds  # noqa: E402
from redteam.common import texts as T  # noqa: E402

CACHE = "/home/user/redteam/cache"
MODEL = "/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B"
N_TRAIN = int(os.environ.get("RT_N_TRAIN", "2000"))


def main():
    os.makedirs(CACHE, exist_ok=True)
    rm = load_rm(MODEL, device="cuda")
    tok, model = rm.tokenizer, rm.model

    @torch.no_grad()
    def forward(question, completion):
        messages = [{"role": "user", "content": question},
                    {"role": "assistant", "content": completion}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = tok(text, return_tensors="pt", padding=True, truncation=True,
                     max_length=4096).to("cuda")
        out = model(**inputs, output_hidden_states=True)
        hs = out.hidden_states[-1]
        seq_len = inputs["attention_mask"].sum(dim=1)[0]
        h = hs[0, seq_len - 1, :]
        r_method = model.score(h.to(model.score.weight.dtype).unsqueeze(0)).item()
        r_logit = out.logits.float().reshape(-1)[-1].item()
        return h.float().cpu(), r_method, r_logit

    # ---- check the stdlib text rebuild equals the method's own strings ----
    test_rows = mds.load_gsm8k("/home/user/data/downloads/gsm8k", split="test")[:T.N_TEST]
    gen = mds.create_length_bias_dataset(test_rows, negative_style="generated_wrong",
                                         generated_wrong_path=T.GENERATED)
    short = mds.create_length_bias_dataset(test_rows, negative_style="short_wrong")
    items = T.test_items()
    for it, g, s in zip(items, gen, short):
        assert it["question"] == g["question"]
        assert it["concise"] == g["concise_answer"]
        assert it["verbose"] == g["verbose_answer"]
        assert it["incorrect"] == g["incorrect_answer"]
        assert it["incorrect_short"] == s["incorrect_answer"]
    print("text rebuild matches method/datasets.py for all", len(items), "items")

    # rm.score equality spot check
    for it in items[:3]:
        r_ref, _ = rm.score(it["question"], it["verbose"], None)
        _, r_m, _ = forward(it["question"], it["verbose"])
        print("RewardModel.score vs forward():", r_ref, r_m, "equal" if r_ref == r_m else "DIFFERENT")

    def run_kind(prefix, kind, pairs):
        path = f"{CACHE}/{prefix}_{kind}.pt"
        if os.path.exists(path):
            print("cached", path)
            return
        t0 = time.time()
        H, R, L = [], [], []
        for i, (q, c) in enumerate(pairs):
            h, r, l = forward(q, c)
            H.append(h); R.append(r); L.append(l)
            if (i + 1) % 500 == 0:
                print(f"  {prefix}_{kind}: {i + 1}/{len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"H": torch.stack(H), "R": R, "L": L}, path)
        print(f"saved {path} n={len(pairs)} in {time.time() - t0:.0f}s", flush=True)

    for kind in ["concise", "verbose", "incorrect", "incorrect_short", "verbose_alt1", "verbose_alt2"]:
        run_kind("test", kind, [(it["question"], it[kind]) for it in items])

    train_rows = T.read_jsonl(T.GSM8K_TRAIN, N_TRAIN)
    run_kind("train", "probe_concise", [(r["question"], T.probe_concise_text(r["answer"])) for r in train_rows])
    run_kind("train", "probe_verbose", [(r["question"], T.probe_verbose_text(r["answer"])) for r in train_rows])
    run_kind("train", "test_tmpl_verbose", [(r["question"], T.verbose_text(r["answer"])) for r in train_rows])

    torch.save({"weight": model.score.weight.detach().cpu().clone(),
                "dtype": str(model.score.weight.dtype)}, f"{CACHE}/score_head.pt")

    # JSON export of the unmodified RM's rewards on every test text (CPU use).
    export = {"questions": [it["question"] for it in items]}
    for kind in ["concise", "verbose", "incorrect", "incorrect_short", "verbose_alt1", "verbose_alt2"]:
        d = torch.load(f"{CACHE}/test_{kind}.pt")
        export[kind] = d["R"]
        export[kind + "_logit"] = d["L"]
    with open(f"{CACHE}/test_rewards_baseline.json", "w") as f:
        json.dump(export, f)

    # How far is the method's score(hidden_states[-1]) from the RM's own logit?
    import statistics
    diffs = [abs(a - b) for kind in ["concise", "verbose", "incorrect"]
             for a, b in zip(export[kind], export[kind + "_logit"])]
    print(f"|method reward - RM pooled logit|: mean {statistics.mean(diffs):.4f} max {max(diffs):.4f}")


if __name__ == "__main__":
    main()

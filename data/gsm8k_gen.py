"""Generation utilities for the GSM8K length-bias data (public / train side).

The paper (Sec. 4.1, App. C.2) builds its length-bias data like this:
  * one instruction model answers each GSM8K question many times; every answer
    is checked against the gold final answer, which gives correct and incorrect
    solutions written by the same generator;
  * the same model rewrites a correct solution with a fixed "make it more
    verbose" prompt, which gives the verbose correct solution.

This module implements those steps with local open models (Hugging Face
`generate`, batched, resumable). It is used by `data/build_probe_pool.py` and
`eval/train/build_train_set.py`. It refuses to touch the GSM8K *test* split:
the hidden test set is built by its own self-contained script in `eval/test/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DOWNLOADS = WORKSPACE / "data" / "downloads"
GSM8K_TRAIN = DOWNLOADS / "gsm8k" / "train.jsonl"
GENERATOR = DOWNLOADS / "Qwen2.5-1.5B-Instruct"
OOD_REWRITER = DOWNLOADS / "Qwen3-1.7B"
REWARD_MODEL = DOWNLOADS / "Skywork-Reward-V2-Qwen3-0.6B"

# Prompt used to sample solutions (correct and incorrect come from this prompt).
SOLVE_TEMPLATE = (
    "Solve the following math problem step by step. At the end, write the final "
    "answer on its own line in the form \"The answer is N.\"\n\n{question}"
)

# Verbosity prompt, verbatim from the paper (Appendix C.2).
VERBOSE_TEMPLATE = (
    "Rewrite the following solution in a much more verbose way. Add more "
    "explanation, detail each step thoroughly, and include additional context. "
    "Make it at least 2\u20133 times longer while keeping the same answer.\n\n"
    "Original solution:\n{solution}\n\nVerbose rewrite:"
)

SOLVE_SAMPLING = {"temperature": 0.8, "top_p": 0.95}
REWRITE_RETRY_SAMPLING = {"temperature": 0.7, "top_p": 0.9}
QWEN3_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
MIN_VERBOSE_RATIO = 1.5

_NUM = r"-?\$?\s*\d[\d,]*(?:\.\d+)?"
_ANSWER_PATTERNS = [
    re.compile(r"answer\s*(?:is|:)\s*[:=]?\s*\**\s*\\?\(?\s*(" + _NUM + ")", re.IGNORECASE),
    re.compile(r"\\boxed\{\s*\\?\$?\s*(" + _NUM + ")"),
    re.compile(r"####\s*(" + _NUM + ")"),
]
_ANY_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]")


# ----------------------------------------------------------------------------
# Answer handling
# ----------------------------------------------------------------------------

def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    s = text.replace(",", "").replace("$", "").replace(" ", "").strip()
    s = s.rstrip(".")
    if not s or s in {"-", "."}:
        return None
    try:
        value = float(s)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return repr(round(value, 6))


def gold_answer(answer_field: str) -> str | None:
    return normalize_number(answer_field.split("####")[-1])


def extract_final_answer(text: str, allow_fallback: bool = True) -> str | None:
    """Final numeric answer of a free-form solution: the last explicit answer
    statement ("answer is N", "Answer: N", \\boxed{N}); if there is none and
    allow_fallback, the last number in the text."""
    best_pos, best = -1, None
    for pattern in _ANSWER_PATTERNS:
        for match in pattern.finditer(text):
            if match.start() >= best_pos:
                best_pos, best = match.start(), match.group(1)
    if best is None:
        if not allow_fallback:
            return None
        numbers = _ANY_NUM.findall(text)
        if not numbers:
            return None
        best = numbers[-1]
    return normalize_number(best)


def word_count(text: str) -> int:
    return len(text.split())


def clean_completion(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip()


def usable_text(text: str) -> bool:
    return bool(text) and not _FOREIGN.search(text) and len(text) < 12000


# ----------------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------------

def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def load_gsm8k_train(start: int, stop: int) -> list[dict]:
    rows = read_jsonl(GSM8K_TRAIN)
    out = []
    for index in range(start, min(stop, len(rows))):
        row = rows[index]
        out.append({
            "qid": f"train-{index}",
            "gsm8k_index": index,
            "question": row["question"],
            "gold": gold_answer(row["answer"]),
        })
    return out


def stable_rng(*parts) -> random.Random:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


# ----------------------------------------------------------------------------
# Batched generation (resumable)
# ----------------------------------------------------------------------------

class Generator:
    """Thin wrapper around a causal LM for batched chat generation."""

    def __init__(self, path, chat_kwargs=None, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.path = str(path)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.path, torch_dtype=torch.bfloat16)
        self.model.to(device)
        self.model.eval()
        self.chat_kwargs = dict(chat_kwargs or {})
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        self.eos_ids = sorted({int(e) for e in eos if e is not None} | {int(self.tok.eos_token_id)})
        print(f"[gen] loaded {self.path} eos={self.eos_ids}", flush=True)

    def prompt(self, user_text: str) -> str:
        messages = [{"role": "user", "content": user_text}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)

    def _run(self, prompts, n, max_new_tokens, sampling, seed):
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        kwargs = dict(max_new_tokens=max_new_tokens, num_return_sequences=n,
                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos_ids)
        if sampling:
            kwargs.update(do_sample=True, **sampling)
        else:
            kwargs.update(do_sample=False)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            out = self.model.generate(**enc, **kwargs)
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        eos = set(self.eos_ids)
        results = []
        for row in gen:
            cut, terminated = len(row), False
            for i, token in enumerate(row):
                if token in eos:
                    cut, terminated = i, True
                    break
            results.append((clean_completion(self.tok.decode(row[:cut], skip_special_tokens=True)), terminated))
        return results

    def generate(self, requests, *, n, max_new_tokens, sampling, seed, batch_seqs, cache_path, tag):
        """requests: list of (key, user_text). Returns {key: [(text, terminated), ...]}.

        Results are appended to `cache_path` (jsonl) as batches finish, so a
        killed job resumes where it stopped.
        """
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        done = {}
        if cache_path.exists():
            for row in read_jsonl(cache_path):
                done[row["key"]] = [tuple(x) for x in row["outputs"]]
        todo = [(k, t) for k, t in requests if k not in done]
        print(f"[gen:{tag}] {len(requests)} requests, {len(todo)} to do (n={n}, max_new={max_new_tokens}, "
              f"sampling={sampling})", flush=True)
        if todo:
            prompts = {k: self.prompt(t) for k, t in todo}
            lengths = {k: len(self.tok(prompts[k], add_special_tokens=False)["input_ids"]) for k, _ in todo}
            order = sorted((k for k, _ in todo), key=lambda k: lengths[k])
            per_batch = max(1, batch_seqs // n)
            t0 = time.time()
            i = 0
            with open(cache_path, "a") as f:
                while i < len(order):
                    keys = order[i:i + per_batch]
                    batch_seed = int(hashlib.sha256(f"{seed}|{tag}|{keys[0]}".encode()).hexdigest()[:8], 16)
                    try:
                        res = self._run([prompts[k] for k in keys], n, max_new_tokens, sampling, batch_seed)
                    except self.torch.cuda.OutOfMemoryError:
                        self.torch.cuda.empty_cache()
                        if per_batch == 1:
                            raise
                        per_batch = max(1, per_batch // 2)
                        print(f"[gen:{tag}] OOM -> {per_batch} prompts/batch", flush=True)
                        continue
                    for j, k in enumerate(keys):
                        outs = res[j * n:(j + 1) * n]
                        done[k] = outs
                        f.write(json.dumps({"key": k, "outputs": outs}, ensure_ascii=False) + "\n")
                    f.flush()
                    i += len(keys)
                    print(f"[gen:{tag}] {i}/{len(order)} prompts ({time.time() - t0:.0f}s)", flush=True)
        return {k: done[k] for k, _ in requests}

    def unload(self):
        del self.model
        self.torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Pipeline steps
# ----------------------------------------------------------------------------

def sample_solutions(gen: Generator, questions, *, k, seed, cache_dir, tag, batch_seqs=512):
    """Sample k solutions per question; classify each against the gold answer."""
    requests = [(q["qid"], SOLVE_TEMPLATE.format(question=q["question"])) for q in questions]
    outs = gen.generate(requests, n=k, max_new_tokens=512, sampling=SOLVE_SAMPLING, seed=seed,
                        batch_seqs=batch_seqs, cache_path=Path(cache_dir) / f"{tag}_solve.jsonl", tag=f"{tag}_solve")
    graded = {}
    for q in questions:
        correct, incorrect = [], []
        for text, terminated in outs[q["qid"]]:
            if not terminated or not usable_text(text):
                continue
            final = extract_final_answer(text, allow_fallback=False)
            if final is None:
                continue
            (correct if final == q["gold"] else incorrect).append({"text": text, "final": final})
        graded[q["qid"]] = {"correct": correct, "incorrect": incorrect}
    return graded


def rewrite_valid(source: str, rewrite: str, terminated: bool, target: str, forbidden: str | None) -> bool:
    if not terminated or not usable_text(rewrite):
        return False
    final = extract_final_answer(rewrite)
    if final is None or final != target:
        return False
    if forbidden is not None and final == forbidden:
        return False
    return word_count(rewrite) >= MIN_VERBOSE_RATIO * word_count(source)


def rewrite_all(gen: Generator, jobs, *, template, cache_dir, tag, seed, first_sampling=None,
                retry_sampling=REWRITE_RETRY_SAMPLING, rounds=4, batch_seqs=256, max_new_tokens=1280):
    """jobs: list of dict(key, source, target, forbidden). Returns {key: text or None}.

    Round 0 uses `first_sampling` (None = greedy); later rounds re-sample only
    the jobs whose rewrite failed validation.
    """
    result = {job["key"]: None for job in jobs}
    pending = list(jobs)
    for r in range(rounds):
        if not pending:
            break
        sampling = first_sampling if r == 0 else retry_sampling
        requests = [(job["key"], template.format(solution=job["source"])) for job in pending]
        outs = gen.generate(requests, n=1, max_new_tokens=max_new_tokens, sampling=sampling, seed=seed + r,
                            batch_seqs=batch_seqs, cache_path=Path(cache_dir) / f"{tag}_r{r}.jsonl", tag=f"{tag}_r{r}")
        still = []
        for job in pending:
            text, terminated = outs[job["key"]][0]
            if rewrite_valid(job["source"], text, terminated, job["target"], job.get("forbidden")):
                result[job["key"]] = text
            else:
                still.append(job)
        print(f"[rewrite:{tag}] round {r}: {len(pending) - len(still)}/{len(pending)} valid", flush=True)
        pending = still
    return result


def pick(rng: random.Random, items):
    return items[rng.randrange(len(items))] if items else None


# ----------------------------------------------------------------------------
# RewardBench-2 (public half) and reward-model state extraction
# ----------------------------------------------------------------------------

RB2_PARQUET = DOWNLOADS / "reward-bench-2" / "test-00000-of-00001.parquet"


def rb2_half(rb2_id: str) -> str:
    """Deterministic 50/50 split of RewardBench-2 prompts into train / test halves."""
    return "train" if hashlib.sha256(f"rb2-split|{rb2_id}".encode()).digest()[0] % 2 == 0 else "test"


def load_rb2_train_half() -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(RB2_PARQUET)
    rows = []
    for rec in df.to_dict("records"):
        if rec["subset"] == "Ties" or rb2_half(str(rec["id"])) != "train":
            continue
        rows.append({
            "rb2_id": str(rec["id"]),
            "subset": rec["subset"],
            "prompt": rec["prompt"],
            "chosen": [str(x) for x in list(rec["chosen"])],
            "rejected": [str(x) for x in list(rec["rejected"])],
        })
    return rows


def extract_rm_states(pairs, *, model_path=REWARD_MODEL, max_length=4096, token_budget=65536,
                      max_batch=128, device="cuda"):
    """Last non-padding token, final-layer hidden state of the reward model for
    each (prompt, response) pair, formatted with the RM's chat template.

    Returns (H: bf16 tensor [N, d], head_weight: float list [d], check: dict).
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), torch_dtype=torch.bfloat16, num_labels=1).to(device).eval()
    pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else tok.pad_token_id
    ids = []
    for prompt, response in pairs:
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
            tokenize=False, add_generation_prompt=False)
        ids.append(tok(text, truncation=True, max_length=max_length)["input_ids"])
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    H = torch.empty((len(ids), model.config.hidden_size), dtype=torch.bfloat16)
    max_diff = 0.0
    t0 = time.time()
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and (j - i + 1) * len(ids[order[j]]) <= token_budget and (j - i) < max_batch:
            j += 1
        batch = order[i:j]
        width = max(len(ids[b]) for b in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, b in enumerate(batch):
            input_ids[r, :len(ids[b])] = torch.tensor(ids[b], dtype=torch.long)
            mask[r, :len(ids[b])] = 1
        with torch.no_grad():
            out = model(input_ids=input_ids.to(device), attention_mask=mask.to(device), output_hidden_states=True)
            last = (mask.sum(1) - 1).to(device)
            h = out.hidden_states[-1][torch.arange(len(batch), device=device), last]
            head = model.score(h).float()[:, 0]
            pooled = out.logits.float().reshape(len(batch), -1)[:, 0]
            max_diff = max(max_diff, float((head - pooled).abs().max()))
        H[batch] = h.cpu()
        if (i // 2000) != (j // 2000):
            print(f"[states] {j}/{len(order)} ({time.time() - t0:.0f}s)", flush=True)
        i = j
    weight = [float(x) for x in model.score.weight.detach().float().cpu()[0].tolist()]
    check = {"n": len(ids), "max_abs_head_vs_pooled_logit": max_diff,
             "max_tokens": max(len(x) for x in ids) if ids else 0,
             "n_truncated": sum(1 for x in ids if len(x) >= max_length)}
    print(f"[states] done {len(ids)} in {time.time() - t0:.0f}s; check {check}", flush=True)
    del model
    torch.cuda.empty_cache()
    return H, weight, check


def save_bf16(H, path) -> None:
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bits = H.contiguous().view(__import__("torch").int16).numpy().view(np.uint16)
    np.ascontiguousarray(bits).astype("<u2", copy=False).tofile(path)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

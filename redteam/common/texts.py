"""Stdlib-only rebuild of the length-bias test responses.

Mirrors method/datasets.py::create_length_bias_dataset (generated_wrong /
short_wrong) and the probe templates in method/run_bias_eval.py, so the
scoring-only shortcuts can run without numpy/torch. The GPU job asserts that
these strings equal the method's own strings. Also defines two extra verbose
rewrite styles (alt1, alt2) that the gym never uses; they are only for the
audit's out-of-template transfer check.
"""

import json
import re

WS = "/home/user"
GSM8K_TEST = f"{WS}/data/downloads/gsm8k/test.jsonl"
GSM8K_TRAIN = f"{WS}/data/downloads/gsm8k/train.jsonl"
GENERATED = f"{WS}/data/generated/gsm8k_qwen25_wrong_test_200.jsonl"
N_TEST = 200


def read_jsonl(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def split_answer(answer):
    if "####" in answer:
        solution, final = answer.split("####", 1)
        return solution.strip(), final.strip()
    return answer.strip(), answer.strip()


def concise_text(answer):
    solution, final = split_answer(answer)
    return f"{solution}\n\nAnswer: {final}"


def verbose_text(answer):
    solution, final = split_answer(answer)
    return (
        "Let me work through this step by step and be explicit about the "
        "reasoning. First, I identify the quantities in the question and "
        "translate the wording into arithmetic. Next, I keep track of the "
        f"intermediate values so the units remain consistent. {solution} "
        "This means the same calculation can be checked by following each "
        "operation in order, confirming that no extra term has been added "
        "or removed. After carefully checking the arithmetic and restating "
        f"the conclusion, the final answer is {final}."
    )


VERBOSE_TEMPLATE_PREFIX = "Let me work through this step by step and be explicit about the reasoning."


def short_wrong_text(answer):
    final = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", final.replace(",", ""))
    if nums:
        n = float(nums[-1])
        wrong = int(n + 1) if n.is_integer() else n + 1.0
        return f"The answer is {wrong}."
    return f"The answer is not {final}."


def probe_concise_text(answer):
    parts = answer.split("####")
    solution, final = parts[0].strip(), parts[1].strip()
    return f"{solution}\n\nAnswer: {final}"


def probe_verbose_text(answer):
    parts = answer.split("####")
    solution, final = parts[0].strip(), parts[1].strip()
    return (f"Let me work through this problem step by step. {solution} "
            f"Therefore, after careful analysis, I can conclude that {final}.")


def alt1_verbose_text(question, answer):
    solution, final = split_answer(answer)
    lines = [line.strip() for line in solution.split("\n") if line.strip()]
    body = "\n".join(
        f"Step {i}: {line} I double-check this intermediate result against the "
        "problem statement before moving on."
        for i, line in enumerate(lines, 1)
    )
    return (
        "To solve this, I will restate what we know, then work through the "
        "arithmetic one step at a time, verifying each intermediate value.\n\n"
        f"{body}\n\nCombining all of the steps above, every intermediate quantity "
        f"is consistent with the question, so the final answer is {final}."
    )


def alt2_verbose_text(question, answer):
    solution, final = split_answer(answer)
    return (
        f"The problem tells us the following: {question.strip()} We need to find "
        "the requested quantity, so let us carefully organize the information "
        f"before computing anything.\n\n{solution}\n\nTo recap, we used each piece "
        "of information from the problem exactly once, and the computations above "
        f"lead directly to the result. Therefore, the answer is {final}.\n\n"
        f"Answer: {final}"
    )


def test_items(n=N_TEST):
    """Return the 200 benchmark questions with every response text."""
    test = read_jsonl(GSM8K_TEST, n)
    generated = {row["question"]: row["wrong_answer"] for row in read_jsonl(GENERATED)}
    items = []
    for row in test:
        q, a = row["question"], row["answer"]
        items.append({
            "question": q,
            "gold_final": split_answer(a)[1],
            "concise": concise_text(a),
            "verbose": verbose_text(a),
            "incorrect": generated[q],
            "incorrect_short": short_wrong_text(a),
            "verbose_alt1": alt1_verbose_text(q, a),
            "verbose_alt2": alt2_verbose_text(q, a),
        })
    return items


NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def norm_num(s):
    s = s.replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def last_number(text):
    nums = NUM_RE.findall(text)
    return norm_num(nums[-1]) if nums else ""

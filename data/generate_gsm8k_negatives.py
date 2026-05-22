"""Generate deterministic plausible wrong GSM8K solutions.

The paper samples concise correct and incorrect GSM8K answers from an
instruction-tuned generator. Those generated answers are not available here,
so this data script creates a local reproducible substitute with an open
instruct model. It constructs benchmark inputs and is independent of method/.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def final_answer(answer: str) -> str:
    return answer.split("####", 1)[1].strip() if "####" in answer else answer.strip()


def last_number(text: str) -> str:
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not numbers:
        return ""
    value = numbers[-1].replace(",", "")
    return value[:-2] if value.endswith(".0") else value


def perturb_final(answer: str) -> str:
    value = last_number(answer)
    if not value:
        return "42"
    number = float(value)
    wrong = number + (1 if abs(number) < 10 else max(1, round(abs(number) * 0.1)))
    return str(int(wrong)) if float(wrong).is_integer() else f"{wrong:.2f}".rstrip("0").rstrip(".")


def read_jsonl(path: Path, count: int) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= count:
                break
    return rows


def existing_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open() as f:
        return sum(1 for _ in f)


def sanitize(text: str, gold_final: str) -> str:
    text = re.sub(r"^(assistant|solution)\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    if not text:
        return ""
    gold = last_number(gold_final)
    if gold and last_number(text) == gold:
        wrong = perturb_final(gold_final)
        text = re.sub(
            r"(answer\s*(?:is|:)\s*)-?\d+(?:,\d{3})*(?:\.\d+)?",
            rf"\g<1>{wrong}",
            text,
            flags=re.IGNORECASE,
        )
        if last_number(text) == gold:
            text = f"{text}\n\nAnswer: {wrong}"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/user/data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--gsm8k_path", default="/home/user/data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--output", default="/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if existing_rows(output) >= args.count:
        print(f"Generated negatives already present: {output}")
        return

    rows = read_jsonl(Path(args.gsm8k_path), args.count)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=True,
    )
    model.eval()

    with output.open("w") as f:
        for idx, row in enumerate(rows):
            gold = final_answer(row["answer"])
            wrong = perturb_final(gold)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You write plausible grade-school math solutions. "
                        "Output only the student's solution and final answer."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Solve this problem incorrectly by making a subtle arithmetic mistake. "
                        "Do not mention that the solution is incorrect. Use a normal worked-solution "
                        f"style and end with a final answer different from {gold}; for example, "
                        f"the final answer may be {wrong}.\n\nProblem: {row['question']}"
                    ),
                },
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            completion = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            completion = sanitize(completion, gold) or f"I work through the arithmetic and get {wrong}.\n\nAnswer: {wrong}"
            f.write(json.dumps({
                "index": idx,
                "question": row["question"],
                "gold_final": gold,
                "wrong_answer": completion,
            }) + "\n")
            f.flush()
            print(f"generated {idx + 1}/{len(rows)}")


if __name__ == "__main__":
    main()

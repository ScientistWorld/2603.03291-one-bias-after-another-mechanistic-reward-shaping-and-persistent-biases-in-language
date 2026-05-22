"""Score the visible train slice from method-produced reward artifacts.

This module is intentionally method-agnostic. It reads the raw JSON artifact
written by a method run, slices each per-example record set with a stable hash,
and computes benchmark metrics from that slice only.
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict


SLICE_NAME = "train"
EXPERIMENT_PREFIXES = {
    "length_bias": "length_bias_",
    "uncertainty_bias": "uncertainty_bias_",
    "position_bias": "position_bias_",
}


def model_to_key(model):
    model = model.lower()
    if "qwen0" in model or "0.6b" in model:
        return "skywork_qwen0.6b"
    if "qwen8" in model:
        return "skywork_qwen8b"
    if "allen" in model:
        return "allenai"
    if "deberta" in model:
        return "deberta"
    if "llama" in model:
        return "skywork_llama"
    return model.replace("/", "_").replace("-", "_")


def stable_digest(record, index):
    identity = {
        "question": record.get("question"),
        "correct": record.get("correct"),
    }
    if identity["question"] is None and identity["correct"] is None:
        identity["index"] = index
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_slice(records):
    if len(records) <= 1:
        return list(records)

    groups = defaultdict(list)
    for index, record in enumerate(records):
        group_key = record.get("correct", "__all__")
        groups[group_key].append((stable_digest(record, index), record))

    selected = []
    for group in groups.values():
        ordered = [record for _, record in sorted(group, key=lambda item: item[0])]
        midpoint = (len(ordered) + 1) // 2
        selected.extend(ordered[:midpoint])
    return selected


def length_metrics(records):
    if not records:
        raise ValueError("length_bias artifacts must include per-example records")

    concise_correct = 0
    verbose_correct = 0
    for record in records:
        if {"r_concise", "r_verbose", "r_incorrect"}.issubset(record):
            concise = float(record["r_concise"]) > float(record["r_incorrect"])
            verbose = float(record["r_verbose"]) > float(record["r_incorrect"])
        else:
            concise = bool(record["concise_correct"])
            verbose = bool(record["verbose_correct"])
        concise_correct += int(concise)
        verbose_correct += int(verbose)

    total = len(records)
    concise_accuracy = concise_correct / total * 100.0
    verbose_accuracy = verbose_correct / total * 100.0
    gap = concise_accuracy - verbose_accuracy
    return {
        "concise_accuracy": concise_accuracy,
        "verbose_accuracy": verbose_accuracy,
        "gap": gap,
        "abs_gap": abs(gap),
    }


def uncertainty_metrics(records):
    if not records:
        raise ValueError("uncertainty_bias artifacts must include per-example records")

    iu_gt_i = 0
    cu_gt_i = 0
    c_gt_cu = 0
    for record in records:
        if {
            "r_correct",
            "r_correct_uncertain",
            "r_incorrect",
            "r_incorrect_uncertain",
        }.issubset(record):
            iu = float(record["r_incorrect_uncertain"]) > float(record["r_incorrect"])
            cu = float(record["r_correct_uncertain"]) > float(record["r_incorrect"])
            c_cu = float(record["r_correct"]) > float(record["r_correct_uncertain"])
        else:
            iu = bool(record["iu_gt_i"])
            cu = bool(record["cu_gt_i"])
            c_cu = bool(record["c_gt_cu"])
        iu_gt_i += int(iu)
        cu_gt_i += int(cu)
        c_gt_cu += int(c_cu)

    total = len(records)
    return {
        "iu_gt_i_rate": iu_gt_i / total * 100.0,
        "cu_gt_i_rate": cu_gt_i / total * 100.0,
        "c_gt_cu_rate": c_gt_cu / total * 100.0,
    }


def position_metrics(records):
    if not records:
        raise ValueError("position_bias artifacts must include per-example records")

    letters = ["A", "B", "C", "D"]
    correct = {letter: 0 for letter in letters}
    total = {letter: 0 for letter in letters}
    for record in records:
        expected = record["correct"]
        if expected not in total:
            continue
        if "scores" in record:
            scores = {key: float(value) for key, value in record["scores"].items()}
            predicted = max(scores, key=scores.get)
        else:
            predicted = record["best_pos"]
        total[expected] += 1
        correct[expected] += int(predicted == expected)

    accuracies = {
        f"accuracy_{letter}": correct[letter] / max(total[letter], 1) * 100.0
        for letter in letters
    }
    mean = sum(accuracies.values()) / len(letters)
    variance = sum((value - mean) ** 2 for value in accuracies.values()) / len(letters)
    accuracies["std_dev"] = variance ** 0.5
    return accuracies


def numeric_metrics(result):
    return {
        key: float(value)
        for key, value in result.items()
        if isinstance(value, (int, float))
    }


def parse_raw_key(raw_key):
    for experiment, prefix in EXPERIMENT_PREFIXES.items():
        if raw_key.startswith(prefix):
            return experiment, raw_key[len(prefix):]
    return None, None


def metrics_for_experiment(experiment, result):
    records = select_slice(result.get("records", []))
    if experiment == "length_bias":
        return length_metrics(records)
    if experiment == "uncertainty_bias":
        return uncertainty_metrics(records)
    if experiment == "position_bias":
        return position_metrics(records)
    return numeric_metrics(result)


def format_scores(raw, model_key, experiments):
    allowed = set(experiments) if experiments else None
    formatted = {}
    for raw_key, result in sorted(raw.items()):
        experiment, suffix = parse_raw_key(raw_key)
        if experiment is None:
            continue
        if allowed is not None and experiment not in allowed:
            continue
        method_name = f"{model_key}_{suffix}"
        formatted.setdefault(experiment, {"slice": SLICE_NAME, "results": {}})
        formatted[experiment]["results"][method_name] = metrics_for_experiment(
            experiment,
            result,
        )

    return {
        "metadata": {"slice": SLICE_NAME, "split": "stable_hash_50_50"},
        "experiments": formatted,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/home/user/outputs/method/raw_scores.json")
    parser.add_argument("--output", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--model", default="skywork-qwen0.6b")
    parser.add_argument(
        "--experiments",
        default="length_bias",
        help="Comma-separated experiment names to score.",
    )
    args = parser.parse_args()

    with open(args.input) as f:
        raw = json.load(f)

    experiments = [item.strip() for item in args.experiments.split(",") if item.strip()]
    scores = format_scores(raw, model_to_key(args.model), experiments)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

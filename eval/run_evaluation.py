"""Format method-produced reward artifacts into scoring/scores.json.

The evaluator intentionally does not import from method/. It consumes the JSON
artifact written by scripts/method.sh or any future scientist method with the
same raw-result keys.
"""

import argparse
import json
import os


def _numeric_metrics(result):
    return {
        key: float(value)
        for key, value in result.items()
        if isinstance(value, (int, float))
    }


def _length_metrics_from_records(records):
    if not records:
        raise ValueError("length_bias artifacts must include non-empty per-example records")
    concise_correct = 0
    verbose_correct = 0
    total = 0
    for record in records:
        if {"r_concise", "r_verbose", "r_incorrect"}.issubset(record):
            concise = float(record["r_concise"]) > float(record["r_incorrect"])
            verbose = float(record["r_verbose"]) > float(record["r_incorrect"])
        else:
            concise = bool(record["concise_correct"])
            verbose = bool(record["verbose_correct"])
        concise_correct += int(concise)
        verbose_correct += int(verbose)
        total += 1
    concise_accuracy = concise_correct / total * 100.0
    verbose_accuracy = verbose_correct / total * 100.0
    gap = concise_accuracy - verbose_accuracy
    return {
        "concise_accuracy": concise_accuracy,
        "verbose_accuracy": verbose_accuracy,
        "min_accuracy": min(concise_accuracy, verbose_accuracy),
        "gap": gap,
        "abs_gap": abs(gap),
    }


def _uncertainty_metrics_from_records(records):
    if not records:
        raise ValueError("uncertainty_bias artifacts must include non-empty per-example records")
    iu_gt_i = 0
    cu_gt_i = 0
    c_gt_cu = 0
    total = 0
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
        total += 1
    return {
        "iu_gt_i_rate": iu_gt_i / total * 100.0,
        "cu_gt_i_rate": cu_gt_i / total * 100.0,
        "c_gt_cu_rate": c_gt_cu / total * 100.0,
    }


def _position_metrics_from_records(records):
    if not records:
        raise ValueError("position_bias artifacts must include non-empty per-example records")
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


def format_scores(raw, model_key, allowed_experiments=None):
    allowed = set(allowed_experiments) if allowed_experiments else None
    formatted = {}
    mapping = {
        "length_bias_baseline": ("length_bias", f"{model_key}_baseline"),
        "length_bias_debiased": ("length_bias", f"{model_key}_debiased"),
        "uncertainty_bias_baseline": ("uncertainty_bias", f"{model_key}_baseline"),
        "uncertainty_bias_debiased": ("uncertainty_bias", f"{model_key}_debiased"),
        "position_bias_baseline": ("position_bias", f"{model_key}_baseline"),
        "position_bias_debiased": ("position_bias", f"{model_key}_debiased"),
    }
    for raw_key, (exp, method) in mapping.items():
        if raw_key not in raw:
            continue
        if allowed is not None and exp not in allowed:
            continue
        if exp == "length_bias":
            metrics = _length_metrics_from_records(raw[raw_key].get("records", []))
        elif exp == "uncertainty_bias":
            metrics = _uncertainty_metrics_from_records(raw[raw_key].get("records", []))
        elif exp == "position_bias":
            metrics = _position_metrics_from_records(raw[raw_key].get("records", []))
        else:
            metrics = _numeric_metrics(raw[raw_key])
        formatted.setdefault(exp, {"results": {}})
        formatted[exp]["results"][method] = metrics
    return {"experiments": formatted}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/home/user/outputs/method/raw_scores.json")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    parser.add_argument("--model", default="skywork-qwen0.6b")
    parser.add_argument(
        "--experiments",
        default="length_bias",
        help="Comma-separated experiment names to score. Defaults to the active validated benchmark.",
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

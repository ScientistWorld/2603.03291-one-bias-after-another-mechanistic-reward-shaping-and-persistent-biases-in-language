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


def format_scores(raw, model_key):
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
        formatted.setdefault(exp, {"results": {}})
        formatted[exp]["results"][method] = _numeric_metrics(raw[raw_key])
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
    args = parser.parse_args()

    with open(args.input) as f:
        raw = json.load(f)
    scores = format_scores(raw, model_to_key(args.model))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

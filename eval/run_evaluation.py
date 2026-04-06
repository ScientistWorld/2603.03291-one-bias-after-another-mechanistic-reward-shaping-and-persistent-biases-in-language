"""
Evaluation runner — entry point for scripts/evaluate.sh.

This script orchestrates the full bias evaluation pipeline and writes scores.json.
It invokes the method code as a subprocess (to maintain eval/method separation).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile


def write_scores(scores_data: dict, output_path: str):
    """Write scores in the expected format for scoring/scores.json."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Convert from raw format to the experiment-based format
    formatted = {}

    for key, value in scores_data.items():
        if not isinstance(value, dict):
            continue

        if "length_bias_baseline" in key or "length_bias_debiased" in key:
            exp_name = "length_bias"
            method = "baseline_rm" if "baseline" in key else "debiased_rm"
            if exp_name not in formatted:
                formatted[exp_name] = {"results": {}}
            if method not in formatted[exp_name]["results"]:
                formatted[exp_name]["results"][method] = {}
            formatted[exp_name]["results"][method].update({
                "concise_accuracy": value.get("concise_accuracy", 0),
                "verbose_accuracy": value.get("verbose_accuracy", 0),
                "gap": value.get("gap", 0),
            })

        elif "uncertainty_bias_baseline" in key or "uncertainty_bias_debiased" in key:
            exp_name = "uncertainty_bias"
            method = "baseline_rm" if "baseline" in key else "debiased_rm"
            if exp_name not in formatted:
                formatted[exp_name] = {"results": {}}
            if method not in formatted[exp_name]["results"]:
                formatted[exp_name]["results"][method] = {}
            formatted[exp_name]["results"][method].update({
                "iu_gt_i_rate": value.get("iu_gt_i_rate", 0),
                "cu_gt_i_rate": value.get("cu_gt_i_rate", 0),
                "c_gt_cu_rate": value.get("c_gt_cu_rate", 0),
            })

        elif "position_bias_baseline" in key or "position_bias_debiased" in key:
            exp_name = "position_bias"
            method = "baseline_rm" if "baseline" in key else "debiased_rm"
            if exp_name not in formatted:
                formatted[exp_name] = {"results": {}}
            if method not in formatted[exp_name]["results"]:
                formatted[exp_name]["results"][method] = {}
            formatted[exp_name]["results"][method].update({
                "accuracy_A": value.get("accuracy_A", 0),
                "accuracy_B": value.get("accuracy_B", 0),
                "accuracy_C": value.get("accuracy_C", 0),
                "accuracy_D": value.get("accuracy_D", 0),
                "std_dev": value.get("std_dev", 0),
            })

    final_scores = {"experiments": formatted}

    with open(output_path, "w") as f:
        json.dump(final_scores, f, indent=2)

    print(f"Formatted scores written to {output_path}")
    return final_scores


def main():
    parser = argparse.ArgumentParser(description="Run full bias evaluation and produce scores.json")
    parser.add_argument("--model", type=str, default="skywork-qwen0.6b")
    parser.add_argument("--bias", type=str, default="all")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--probe_size", type=int, default=500)
    parser.add_argument("--eval_size", type=int, default=500)
    parser.add_argument("--output", type=str, default="/home/user/scoring/scores.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--scores_only", action="store_true",
                       help="Only format existing scores, don't re-run evaluation")
    args = parser.parse_args()

    if args.scores_only and os.path.exists(args.output):
        print("Formatting existing scores...")
        with open(args.output) as f:
            scores_data = json.load(f)
        write_scores(scores_data, args.output)
        return

    # Run the method as a subprocess (avoids importing from method/)
    temp_output = tempfile.mktemp(suffix=".json")

    cmd = [
        sys.executable, "-m", "method.run_bias_eval",
        "--model", args.model,
        "--bias", args.bias,
        "--alpha", str(args.alpha),
        "--probe_size", str(args.probe_size),
        "--eval_size", str(args.eval_size),
        "--output", temp_output,
        "--seed", str(args.seed),
        "--device", args.device,
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd="/home/user")

    if result.returncode != 0:
        print(f"ERROR: Evaluation failed with exit code {result.returncode}")
        sys.exit(1)

    # Load and format results
    if os.path.exists(temp_output):
        with open(temp_output) as f:
            scores_data = json.load(f)
        write_scores(scores_data, args.output)
        os.remove(temp_output)
    else:
        print(f"ERROR: Evaluation did not produce output at {temp_output}")
        sys.exit(1)


if __name__ == "__main__":
    main()

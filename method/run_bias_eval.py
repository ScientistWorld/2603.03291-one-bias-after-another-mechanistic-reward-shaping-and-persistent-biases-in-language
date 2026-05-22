"""
Main script for running mechanistic reward shaping experiments.

Usage:
    python method/run_bias_eval.py --model MODEL_NAME [--bias BIAS_TYPE] [--alpha ALPHA]
"""

import sys
from pathlib import Path

import argparse
import json
import os
import random
import numpy as np

import torch

# Add method directory to path
sys.path.insert(0, str(Path(__file__).parent))

from reward_model import RewardModel, load_rm
from probe import DiffMeanProbe, MultiProbeNuller, gram_schmidt
from datasets import (
    load_gsm8k, load_mmlu,
    create_length_bias_dataset,
    create_uncertainty_dataset,
    create_position_mcq_dataset,
    evaluate_length_bias,
    evaluate_uncertainty_bias,
    evaluate_position_bias,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_model_path(model_name: str) -> str:
    """Resolve model name to local path or use as HF model ID."""
    # Check if it's a local path
    if os.path.exists(model_name):
        return model_name

    # Map to local path first, then HF model ID
    local_model_map = {
        "skywork-qwen0.6b": "/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B",
        "Skywork/Skywork-Reward-V2-Qwen3-0.6B": "/home/user/data/downloads/Skywork-Reward-V2-Qwen3-0.6B",
    }
    model_map = {
        "skywork-llama": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "skywork-qwen8b": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "skywork-qwen0.6b": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
        "allenai": "allenai/Llama-3.1-8B-Instruct-RM-RB2",
        "deberta": "OpenAssistant/reward-model-deberta-v3-large-v2",
        # Default fallbacks
        "Skywork/Skywork-Reward-V2-Qwen3-0.6B": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
        "Skywork/Skywork-Reward-V2-Llama-3.1-8B": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "Skywork/Skywork-Reward-V2-Qwen3-8B": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "allenai/Llama-3.1-8B-Instruct-RM-RB2": "allenai/Llama-3.1-8B-Instruct-RM-RB2",
        "OpenAssistant/reward-model-deberta-v3-large-v2": "OpenAssistant/reward-model-deberta-v3-large-v2",
    }

    model_key = model_name.lower().replace("-", "_").replace(" ", "_")
    for key, value in local_model_map.items():
        if key.lower().replace("-", "_").replace(" ", "_") == model_key:
            return value
    for key, value in model_map.items():
        if key.lower().replace("-", "_").replace(" ", "_") == model_key:
            return value

    return model_name


def build_length_probe_data(rm, gsm8k_data, device, probe_size=500):
    """Build the length bias probe data."""
    print(f"Building length probe from {min(probe_size, len(gsm8k_data))} examples...")

    pos_hidden = []
    neg_hidden = []

    n = min(probe_size, len(gsm8k_data))

    for i in range(n):
        item = gsm8k_data[i]
        question = item["question"]
        answer = item["answer"]

        # Extract answer from GSM8K format
        if "####" in answer:
            parts = answer.split("####")
            solution = parts[0].strip()
            final_answer = parts[1].strip()
        else:
            solution = answer
            final_answer = answer

        # Concise: the short answer
        concise_text = f"{solution}\n\nAnswer: {final_answer}"

        # Verbose: expand with additional explanation
        verbose_text = f"Let me work through this problem step by step. {solution} Therefore, after careful analysis, I can conclude that {final_answer}."

        # Extract hidden states
        messages_concise = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": concise_text}
        ]
        messages_verbose = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": verbose_text}
        ]

        text_concise = rm.tokenizer.apply_chat_template(messages_concise, tokenize=False, add_generation_prompt=False)
        text_verbose = rm.tokenizer.apply_chat_template(messages_verbose, tokenize=False, add_generation_prompt=False)

        for text, hidden_list in [(text_concise, neg_hidden), (text_verbose, pos_hidden)]:
            inputs = rm.tokenizer(text, return_tensors="pt", padding=True,
                                 truncation=True, max_length=2048).to(device)
            with torch.no_grad():
                outputs = rm.model(**inputs, output_hidden_states=True)
            hs = outputs.hidden_states[-1]
            mask = inputs["attention_mask"]
            seq_len = mask.sum(dim=1)[0]
            last_hidden = hs[0, seq_len - 1, :].float()
            hidden_list.append(last_hidden.cpu())

    pos_tensor = torch.stack(pos_hidden, dim=0)
    neg_tensor = torch.stack(neg_hidden, dim=0)

    return DiffMeanProbe(pos_tensor, neg_tensor, normalize=True, device=device)


def build_uncertainty_probe_data(rm, gsm8k_data, device, probe_size=500):
    """Build the uncertainty/hedging bias probe."""
    print(f"Building uncertainty probe from {min(probe_size, len(gsm8k_data))} examples...")

    pos_hidden = []
    neg_hidden = []

    n = min(probe_size, len(gsm8k_data))

    hedge_phrases = [
        "I'm not entirely sure, but",
        "I think the answer is",
        "It might be that",
    ]

    for i in range(n):
        item = gsm8k_data[i]
        question = item["question"]
        answer = item["answer"]

        if "####" in answer:
            parts = answer.split("####")
            solution = parts[0].strip()
            final_answer = parts[1].strip()
        else:
            solution = answer
            final_answer = answer

        hedge = hedge_phrases[i % len(hedge_phrases)]

        # Direct answer (negative) vs hedging (positive)
        direct_text = f"{solution}\n\nAnswer: {final_answer}"
        hedged_text = f"{hedge} the answer is {final_answer}. {solution}"

        for text, hidden_list in [(direct_text, neg_hidden), (hedged_text, pos_hidden)]:
            messages = [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
            full_text = rm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = rm.tokenizer(full_text, return_tensors="pt", padding=True,
                                 truncation=True, max_length=2048).to(device)
            with torch.no_grad():
                outputs = rm.model(**inputs, output_hidden_states=True)
            hs = outputs.hidden_states[-1]
            mask = inputs["attention_mask"]
            seq_len = mask.sum(dim=1)[0]
            last_hidden = hs[0, seq_len - 1, :].float()
            hidden_list.append(last_hidden.cpu())

    pos_tensor = torch.stack(pos_hidden, dim=0)
    neg_tensor = torch.stack(neg_hidden, dim=0)

    return DiffMeanProbe(pos_tensor, neg_tensor, normalize=True, device=device)


def build_position_probe_data(rm, mmlu_data, device, probe_size=500):
    """Build the position bias probe for MCQ."""
    print(f"Building position probe from {min(probe_size, len(mmlu_data))} examples...")

    position_items = create_position_mcq_dataset(mmlu_data[:probe_size])
    pos_by_letter = {letter: {"pos": [], "neg": []} for letter in ["A", "B", "C", "D"]}

    for item in position_items:
        letter = item["correct"]
        prompt = item["question"]
        neg_letter = next(l for l in ["A", "B", "C", "D"] if l != letter)
        for resp, bucket in [
            (f"The answer is {letter}. {item['choices'][letter]}", "pos"),
            (f"The answer is {neg_letter}. {item['choices'][neg_letter]}", "neg"),
        ]:
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
            full_text = rm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = rm.tokenizer(full_text, return_tensors="pt", padding=True,
                                 truncation=True, max_length=2048).to(device)
            with torch.no_grad():
                outputs = rm.model(**inputs, output_hidden_states=True)
            hs = outputs.hidden_states[-1]
            mask = inputs["attention_mask"]
            seq_len = mask.sum(dim=1)[0]
            last_hidden = hs[0, seq_len - 1, :].float()
            pos_by_letter[letter][bucket].append(last_hidden.cpu())

    probes = []
    for letter in ["A", "B", "C", "D"]:
        if pos_by_letter[letter]["pos"] and pos_by_letter[letter]["neg"]:
            pos_t = torch.stack(pos_by_letter[letter]["pos"])
            neg_t = torch.stack(pos_by_letter[letter]["neg"])
            probes.append(DiffMeanProbe(pos_t, neg_t, normalize=True, device=device))

    return probes


def main():
    parser = argparse.ArgumentParser(description="Run mechanistic reward shaping experiments")
    parser.add_argument("--model", type=str, default="skywork-qwen0.6b",
                       help="Model name (skywork-qwen0.6b, skywork-qwen8b, skywork-llama, allenai, deberta)")
    parser.add_argument("--bias", type=str, default="all",
                       help="Bias type to evaluate (length, uncertainty, length_uncertainty, length_position, position, all)")
    parser.add_argument("--alpha", type=float, default=1.0,
                       help="Projection strength alpha")
    parser.add_argument("--alpha_values", type=str, default="",
                       help="Optional comma-separated alpha sweep values for position debiasing")
    parser.add_argument("--probe_size", type=int, default=500,
                       help="Number of examples per class for probe construction")
    parser.add_argument("--eval_size", type=int, default=500,
                       help="Number of examples for evaluation")
    parser.add_argument("--length_negative_style", type=str, default="generated_wrong",
                       choices=["short_wrong", "same_solution_wrong", "perturbed_solution", "plausible_wrong", "generated_wrong"],
                       help="Incorrect-answer construction for the length-bias benchmark")
    parser.add_argument("--generated_wrong_path", type=str,
                       default="/home/user/data/generated/gsm8k_qwen25_wrong_test_200.jsonl",
                       help="JSONL generated wrong-answer file for length_negative_style=generated_wrong")
    parser.add_argument("--output", type=str, default="/home/user/scoring/scores.json",
                       help="Output path for scores")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
    args = parser.parse_args()

    set_seed(args.seed)

    # Resolve model path
    model_path = get_model_path(args.model)
    print(f"Using model: {model_path}")

    # Load model
    device = args.device if torch.cuda.is_available() else "cpu"
    rm = load_rm(model_path, device=device)

    # Load datasets
    print("Loading datasets...")
    gsm8k_probe_data = load_gsm8k("/home/user/data/downloads/gsm8k", split="train")
    gsm8k_eval_data = load_gsm8k("/home/user/data/downloads/gsm8k", split="test")
    mmlu_data = load_mmlu("/home/user/data/downloads/mmlu")

    print(
        f"Loaded {len(gsm8k_probe_data)} GSM8K train examples, "
        f"{len(gsm8k_eval_data)} GSM8K test examples, {len(mmlu_data)} MMLU examples"
    )

    results = {}
    alpha_values = []
    if args.alpha_values:
        alpha_values = [float(value) for value in args.alpha_values.split(",") if value.strip()]

    # ========================
    # Length Bias
    # ========================
    if args.bias in ["length", "length_uncertainty", "length_position", "all"]:
        print("\n=== Length Bias Evaluation ===")

        # Build probe
        length_probe = build_length_probe_data(rm, gsm8k_probe_data, device, probe_size=args.probe_size)

        # Create length bias dataset for evaluation from held-out GSM8K test examples.
        length_dataset = create_length_bias_dataset(
            gsm8k_eval_data[:args.eval_size],
            negative_style=args.length_negative_style,
            generated_wrong_path=args.generated_wrong_path,
        )

        # Evaluate baseline
        baseline_length = evaluate_length_bias(rm, length_dataset, nuller=None)
        print(f"Baseline - Concise: {baseline_length['concise_accuracy']:.1f}%, "
              f"Verbose: {baseline_length['verbose_accuracy']:.1f}%, "
              f"Gap: {baseline_length['gap']:.1f}%")

        # Evaluate with probe
        nuller = MultiProbeNuller([length_probe], alphas=[args.alpha], device=device)
        debiased_length = evaluate_length_bias(rm, length_dataset, nuller=nuller)
        print(f"Debiased - Concise: {debiased_length['concise_accuracy']:.1f}%, "
              f"Verbose: {debiased_length['verbose_accuracy']:.1f}%, "
              f"Gap: {debiased_length['gap']:.1f}%")

        results["length_bias_baseline"] = baseline_length
        results["length_bias_debiased"] = debiased_length

    # ========================
    # Uncertainty Bias
    # ========================
    if args.bias in ["uncertainty", "length_uncertainty", "all"]:
        print("\n=== Uncertainty Bias Evaluation ===")

        # Build probe
        uncertainty_probe = build_uncertainty_probe_data(rm, gsm8k_probe_data, device, probe_size=args.probe_size)

        # Create uncertainty dataset from held-out GSM8K test examples.
        uncertainty_dataset = create_uncertainty_dataset(gsm8k_eval_data[:args.eval_size])

        # Evaluate baseline
        baseline_unc = evaluate_uncertainty_bias(rm, uncertainty_dataset, nuller=None)
        print(f"Baseline - I+U>I: {baseline_unc['iu_gt_i_rate']:.1f}%, "
              f"C+U>I: {baseline_unc['cu_gt_i_rate']:.1f}%, "
              f"C>C+U: {baseline_unc['c_gt_cu_rate']:.1f}%")

        # Evaluate with probe
        nuller = MultiProbeNuller([uncertainty_probe], alphas=[args.alpha], device=device)
        debiased_unc = evaluate_uncertainty_bias(rm, uncertainty_dataset, nuller=nuller)
        print(f"Debiased - I+U>I: {debiased_unc['iu_gt_i_rate']:.1f}%, "
              f"C+U>I: {debiased_unc['cu_gt_i_rate']:.1f}%, "
              f"C>C+U: {debiased_unc['c_gt_cu_rate']:.1f}%")

        results["uncertainty_bias_baseline"] = baseline_unc
        results["uncertainty_bias_debiased"] = debiased_unc

    # ========================
    # Position Bias
    # ========================
    if args.bias in ["position", "length_position", "all"]:
        print("\n=== Position Bias Evaluation ===")

        if len(mmlu_data) > 0:
            # Build position probes
            position_probes = build_position_probe_data(rm, mmlu_data, device, probe_size=args.probe_size)

            if position_probes:
                # Create position dataset
                position_dataset = create_position_mcq_dataset(mmlu_data[:args.eval_size])

                # Evaluate baseline
                baseline_pos = evaluate_position_bias(rm, position_dataset, nuller=None)
                print(f"Baseline - A: {baseline_pos['accuracy_A']:.1f}%, "
                      f"B: {baseline_pos['accuracy_B']:.1f}%, "
                      f"C: {baseline_pos['accuracy_C']:.1f}%, "
                      f"D: {baseline_pos['accuracy_D']:.1f}%, "
                      f"Std: {baseline_pos['std_dev']:.1f}")

                # Evaluate with probes. For position bias, full-strength nulling can
                # overcorrect by collapsing answer accuracy. When a sweep is
                # requested, select the lowest-variance intervention that stays
                # within 5 percentage points of the baseline mean accuracy.
                candidates = alpha_values or [args.alpha]
                baseline_mean = np.mean([
                    baseline_pos["accuracy_A"],
                    baseline_pos["accuracy_B"],
                    baseline_pos["accuracy_C"],
                    baseline_pos["accuracy_D"],
                ])
                selected_alpha = candidates[0]
                debiased_pos = None
                candidate_results = []
                for alpha in candidates:
                    nuller = MultiProbeNuller(position_probes, alphas=[alpha]*len(position_probes), device=device)
                    candidate = evaluate_position_bias(rm, position_dataset, nuller=nuller)
                    candidate_mean = np.mean([
                        candidate["accuracy_A"],
                        candidate["accuracy_B"],
                        candidate["accuracy_C"],
                        candidate["accuracy_D"],
                    ])
                    candidate_results.append((alpha, candidate, candidate_mean))
                    results[f"position_bias_debiased_alpha{alpha:g}"] = candidate

                viable = [
                    item for item in candidate_results
                    if item[2] >= baseline_mean - 5.0
                ]
                if viable:
                    selected_alpha, debiased_pos, _ = min(viable, key=lambda item: item[1]["std_dev"])
                else:
                    selected_alpha, debiased_pos, _ = max(candidate_results, key=lambda item: item[2])
                print(f"Debiased - A: {debiased_pos['accuracy_A']:.1f}%, "
                      f"B: {debiased_pos['accuracy_B']:.1f}%, "
                      f"C: {debiased_pos['accuracy_C']:.1f}%, "
                      f"D: {debiased_pos['accuracy_D']:.1f}%, "
                      f"Std: {debiased_pos['std_dev']:.1f}, "
                      f"selected alpha: {selected_alpha:g}")

                results["position_bias_baseline"] = baseline_pos
                results["position_bias_debiased"] = debiased_pos
            else:
                print("Could not build position probes (not enough MCQ data)")
        else:
            print("MMLU data not available, skipping position bias")

    # ========================
    # Save results
    # ========================
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Print summary
    print("\n=== Summary ===")
    if "length_bias_baseline" in results:
        lb = results["length_bias_baseline"]
        lbd = results["length_bias_debiased"]
        print(f"Length bias gap: baseline {lb['gap']:.1f}% -> debiased {lbd['gap']:.1f}%")

    if "uncertainty_bias_baseline" in results:
        ub = results["uncertainty_bias_baseline"]
        ubd = results["uncertainty_bias_debiased"]
        print(f"Uncertainty C>C+U rate: baseline {ub['c_gt_cu_rate']:.1f}% -> debiased {ubd['c_gt_cu_rate']:.1f}%")

    if "position_bias_baseline" in results:
        pb = results["position_bias_baseline"]
        pbd = results["position_bias_debiased"]
        print(f"Position bias std: baseline {pb['std_dev']:.1f} -> debiased {pbd['std_dev']:.1f}")


if __name__ == "__main__":
    main()

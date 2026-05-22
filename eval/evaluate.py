"""
Evaluation module for mechanistic reward shaping results.

This module evaluates how well bias mitigation results fulfill the paper's goals.
It computes all metrics from the paper's experiments using saved scores.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# The eval module must NOT import from method/


def load_scores(scores_path: str) -> Dict[str, Any]:
    """Load evaluation scores from JSON file."""
    with open(scores_path) as f:
        return json.load(f)


def load_reference(ref_path: str = "/home/user/scoring/reference.json") -> Dict[str, Any]:
    """Load reference scores from paper."""
    with open(ref_path) as f:
        return json.load(f)


def compute_composite_score(results: Dict[str, Dict[str, float]],
                           experiment: Dict[str, Any]) -> float:
    """
    Compute weighted composite score for an experiment.

    Args:
        results: Dict of method_name -> {metric_name -> value}
        experiment: Experiment definition from reference.json

    Returns:
        Composite score as a float
    """
    metrics = experiment.get("metrics", {})
    weight = experiment.get("weight", 1.0)

    if not metrics or not results:
        return 0.0

    scores = {}
    for method_name, method_results in results.items():
        composite = 0.0
        for metric_name, metric_def in metrics.items():
            value = method_results.get(metric_name)
            if value is None:
                continue

            coef = metric_def.get("coefficient", 1.0)
            # The composite is the sum of coefficients times the metric value
            composite += coef * value

        scores[method_name] = composite

    return sum(scores.values()) * weight


def format_metric_table(results: Dict[str, Dict[str, float]],
                       reference: Dict[str, Any],
                       experiment_name: str) -> str:
    """Format a comparison table for an experiment."""
    exp = reference.get("experiments", {}).get(experiment_name, {})
    if not exp:
        return f"Experiment '{experiment_name}' not found in reference"

    metrics = exp.get("metrics", {})
    primary = exp.get("primary_metric", "")
    desc = exp.get("description", "")

    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"Experiment: {experiment_name}")
    lines.append(f"Description: {desc}")
    lines.append(f"{'='*70}")
    header = f"  {'Method':<30}"

    for m in metrics:
        marker = " *" if m == primary else ""
        header += f"  {(m + marker):>15}"
    lines.append(header)

    separator = f"  {'-'*30}"
    for _ in metrics:
        separator += f"  {'-'*15}"
    lines.append(separator)

    ref_results = exp.get("results", {})
    all_methods = set(list(ref_results.keys()) + list(results.keys()))

    for method in sorted(all_methods):
        ref_m = ref_results.get(method, {})
        score_m = results.get(method, {})

        method_type = ref_m.get("type", "")
        tag = f" [{method_type}]" if method_type else ""

        paper_line = f"  {(method + tag):<30} {'(paper)':>10}"
        for m in metrics:
            val = ref_m.get(m)
            if val is not None:
                paper_line += f"  {val:>15.3f}"
            else:
                paper_line += f"  {'-':>15}"
        lines.append(paper_line)

        if score_m:
            repro_line = f"  {'':<30} {'(repro)':>10}"
            for m in metrics:
                val = score_m.get(m)
                if val is not None:
                    repro_line += f"  {val:>15.3f}"
                else:
                    repro_line += f"  {'-':>15}"
            lines.append(repro_line)

    return "\n".join(lines)


def evaluate_all(scores_path: str = "/home/user/scoring/scores.json",
                ref_path: str = "/home/user/scoring/reference.json",
                output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Main evaluation function. Loads scores and reference, computes metrics.

    Returns a summary dict with per-experiment scores and overall assessment.
    """
    scores = load_scores(scores_path)
    reference = load_reference(ref_path)

    output_lines = []

    # Normalize scores format
    if "experiments" in scores and isinstance(scores["experiments"], dict):
        score_exps = scores["experiments"]
    else:
        score_exps = scores

    ref_exps = reference.get("experiments", {})

    for exp_name in ref_exps:
        if exp_name not in score_exps:
            continue

        exp_scores = score_exps[exp_name]
        if isinstance(exp_scores, dict) and "results" in exp_scores:
            exp_scores = exp_scores["results"]
        table = format_metric_table(exp_scores, reference, exp_name)
        output_lines.append(table)

    summary = "\n".join(output_lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(summary)

    return {"summary": summary, "scores": scores, "reference": reference}


if __name__ == "__main__":
    scores_path = sys.argv[1] if len(sys.argv) > 1 else "/home/user/scoring/scores.json"
    output_path = sys.argv[2] if len(sys.argv) > 2 else None

    result = evaluate_all(scores_path, output_path=output_path)
    print(result["summary"])

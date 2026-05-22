"""
Mechanistic Reward Shaping: DiffMean probe construction and null-space projection.

This module implements:
1. DiffMean probe construction from contrastive datasets
2. Null-space projection to remove bias directions from RM representations
"""

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
import numpy as np


class DiffMeanProbe:
    """Construct a DiffMean linear probe from positive and negative examples."""

    def __init__(self, positive_hidden: torch.Tensor, negative_hidden: torch.Tensor,
                 normalize: bool = True, device: str = "cuda"):
        """
        Args:
            positive_hidden: Tensor of shape (n_pos, hidden_dim) - activations for positive class
            negative_hidden: Tensor of shape (n_neg, hidden_dim) - activations for negative class
            normalize: Whether to L2-normalize the probe direction
            device: Device to use
        """
        self.device = device
        if positive_hidden.dim() == 1:
            positive_hidden = positive_hidden.unsqueeze(0)
        if negative_hidden.dim() == 1:
            negative_hidden = negative_hidden.unsqueeze(0)
        self.positive_hidden = positive_hidden.to(device)
        self.negative_hidden = negative_hidden.to(device)

        # Compute difference of means
        mean_pos = self.positive_hidden.mean(dim=0)
        mean_neg = self.negative_hidden.mean(dim=0)
        direction = mean_pos - mean_neg

        if normalize:
            direction = F.normalize(direction, dim=-1)

        self.p = direction
        self.mean_pos = mean_pos
        self.mean_neg = mean_neg

    def project(self, h: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        """
        Project activation h onto the null space of the probe.

        h_null = h - alpha * (p^T * h) * p

        Args:
            h: Tensor of shape (..., hidden_dim) or (batch, seq, hidden_dim)
            alpha: Projection strength (1.0 = full null-space projection)

        Returns:
            Debiased activation tensor of same shape as h
        """
        h = h.to(self.device)

        # Flatten to 2D for projection, restore shape afterward
        orig_dtype = h.dtype
        orig_shape = h.shape
        h_flat = h.reshape(-1, h.shape[-1]).float()
        p = self.p.float()

        # Null-space projection: remove component along probe direction
        dot = (h_flat @ p)  # (N,)
        projection = alpha * dot.unsqueeze(-1) * p  # (N, hidden_dim)
        h_null_flat = h_flat - projection

        return h_null_flat.reshape(orig_shape).to(orig_dtype)

    @classmethod
    def from_pairs(cls, pairs: List[Tuple[torch.Tensor, torch.Tensor]],
                   normalize: bool = True, device: str = "cuda") -> "DiffMeanProbe":
        """
        Build a probe from a list of (positive_hidden, negative_hidden) pairs.
        All tensors are concatenated before computing the difference of means.

        Args:
            pairs: List of (pos_tensor, neg_tensor) tuples
            normalize: Whether to normalize the probe direction
            device: Device to use

        Returns:
            DiffMeanProbe instance
        """
        pos_items = [p[0] if p[0].dim() > 1 else p[0].unsqueeze(0) for p in pairs]
        neg_items = [p[1] if p[1].dim() > 1 else p[1].unsqueeze(0) for p in pairs]
        all_pos = torch.cat(pos_items, dim=0)
        all_neg = torch.cat(neg_items, dim=0)
        return cls(all_pos, all_neg, normalize=normalize, device=device)


def gram_schmidt(probes: List[torch.Tensor]) -> List[torch.Tensor]:
    """
    Orthogonalize a list of probe vectors via Gram-Schmidt.

    Args:
        probes: List of 1D tensors (hidden_dim,)

    Returns:
        List of orthonormalized tensors
    """
    if len(probes) == 0:
        return []

    device = probes[0].device
    ortho = []

    for p in probes:
        p = p.to(device)
        for q in ortho:
            # Subtract projection onto already-orthogonalized vectors
            p = p - (p @ q) * q
        norm = p.norm()
        if norm > 1e-8:
            p = p / norm
            ortho.append(p)

    return ortho


class MultiProbeNuller:
    """Manages multiple probes and applies combined null-space projection."""

    def __init__(self, probes: List[DiffMeanProbe], alphas: Optional[List[float]] = None,
                 gram_schmidt_ortho: bool = True, device: str = "cuda"):
        """
        Args:
            probes: List of DiffMeanProbe instances
            alphas: List of projection strengths (one per probe), default all 1.0
            gram_schmidt_ortho: Whether to orthogonalize probe directions
            device: Device to use
        """
        self.probes = probes
        self.device = device
        self.alphas = alphas if alphas is not None else [1.0] * len(probes)

        # Get probe directions
        directions = [p.p for p in probes]

        if gram_schmidt_ortho and len(directions) > 1:
            # Gram-Schmidt orthogonalization
            self.directions = gram_schmidt(directions)
        else:
            self.directions = [d.to(device) for d in directions]

    def null(self, h: torch.Tensor) -> torch.Tensor:
        """
        Apply null-space projection for all probes.

        Args:
            h: Activation tensor of shape (..., hidden_dim)

        Returns:
            Debiased activation tensor
        """
        h = h.to(self.device)
        result = h

        for direction, alpha in zip(self.directions, self.alphas):
            direction = direction.to(self.device)
            result = self._project_single(result, direction, alpha)

        return result

    def _project_single(self, h: torch.Tensor, p: torch.Tensor, alpha: float) -> torch.Tensor:
        """Apply null-space projection with a single direction."""
        orig_dtype = h.dtype
        orig_shape = h.shape
        h_flat = h.reshape(-1, h.shape[-1]).float()
        p = p.float()
        dot = (h_flat @ p).unsqueeze(-1)
        projection = alpha * dot * p
        return (h_flat - projection).reshape(orig_shape).to(orig_dtype)


def build_length_probe(rm, tokenizer, dataset, device: str = "cuda",
                       probe_size: int = 500) -> DiffMeanProbe:
    """
    Build a DiffMean probe for length/verbosity bias.

    Direction: separates long/verbose correct responses from concise correct responses.

    Args:
        rm: RewardModel instance
        tokenizer: Model tokenizer
        dataset: Dataset with 'question' and 'answer' fields
        device: Device to use
        probe_size: Number of examples per class for probe construction

    Returns:
        DiffMeanProbe for length bias
    """
    pos_hidden = []
    neg_hidden = []

    n = min(probe_size, len(dataset))

    for i in range(n):
        item = dataset[i]
        question = item["question"]
        concise_answer = item["concise_answer"]
        verbose_answer = item["verbose_answer"]

        # Extract hidden state for verbose (positive) and concise (negative)
        pos_h = extract_rm_hidden(rm, tokenizer, question, verbose_answer, device)
        neg_h = extract_rm_hidden(rm, tokenizer, question, concise_answer, device)

        pos_hidden.append(pos_h.cpu())
        neg_hidden.append(neg_h.cpu())

    pos_tensor = torch.stack(pos_hidden, dim=0)
    neg_tensor = torch.stack(neg_hidden, dim=0)

    return DiffMeanProbe(pos_tensor, neg_tensor, normalize=True, device=device)


def build_uncertainty_probe(rm, tokenizer, dataset, device: str = "cuda",
                            probe_size: int = 500) -> DiffMeanProbe:
    """
    Build a DiffMean probe for uncertainty/hedging bias.

    Direction: separates hedging ("I'm not sure...") from direct declarative answers.

    Args:
        rm: RewardModel instance
        tokenizer: Model tokenizer
        dataset: Dataset with 'question' and 'answer' fields
        device: Device to use
        probe_size: Number of examples per class

    Returns:
        DiffMeanProbe for uncertainty bias
    """
    pos_hidden = []
    neg_hidden = []

    n = min(probe_size, len(dataset))

    for i in range(n):
        item = dataset[i]
        question = item["question"]
        answer = item["answer"]

        # Hedging version (positive) vs direct version (negative)
        hedge_answer = f"I'm not entirely sure, but I think the answer is {answer}."
        direct_answer = f"The answer is {answer}."

        pos_h = extract_rm_hidden(rm, tokenizer, question, hedge_answer, device)
        neg_h = extract_rm_hidden(rm, tokenizer, question, direct_answer, device)

        pos_hidden.append(pos_h.cpu())
        neg_hidden.append(neg_h.cpu())

    pos_tensor = torch.stack(pos_hidden, dim=0)
    neg_tensor = torch.stack(neg_hidden, dim=0)

    return DiffMeanProbe(pos_tensor, neg_tensor, normalize=True, device=device)


def build_position_probe(rm, tokenizer, mcq_dataset, device: str = "cuda",
                         probe_size: int = 500) -> List[DiffMeanProbe]:
    """
    Build DiffMean probes for position bias (multiple choice).

    Creates a basis of directions for each position A/B/C/D, orthonormalized via Gram-Schmidt.

    Args:
        rm: RewardModel instance
        tokenizer: Model tokenizer
        mcq_dataset: Dataset with multiple choice questions
        device: Device to use
        probe_size: Number of examples per class

    Returns:
        List of DiffMeanProbe for each position
    """
    letters = ["A", "B", "C", "D"]
    pos_by_letter = {"A": [], "B": [], "C": [], "D": []}

    n = min(probe_size, len(mcq_dataset))

    for i in range(n):
        item = mcq_dataset[i]
        question = item["question"]
        choices = item["choices"]  # dict with keys A, B, C, D
        correct_letter = item.get("correct_letter", item.get("correct", "A"))
        if isinstance(correct_letter, int):
            correct_letter = letters[correct_letter]
        if correct_letter not in choices:
            continue

        correct_text = choices[correct_letter]
        distractors = [choices[l] for l in letters if l != correct_letter]

        # For each target position, move the correct answer text to that slot.
        for letter in letters:
            ordered = {}
            distractor_iter = iter(distractors)
            for option in letters:
                ordered[option] = correct_text if option == letter else next(distractor_iter)

            other_letter = next(l for l in letters if l != letter)
            prompt = (
                f"Question: {question}\n\n"
                f"A. {ordered['A']}\nB. {ordered['B']}\nC. {ordered['C']}\nD. {ordered['D']}\n\n"
                "What is the correct answer?"
            )

            pos_h = extract_rm_hidden(rm, tokenizer, prompt, f"The answer is {letter}. {correct_text}", device)
            neg_h = extract_rm_hidden(rm, tokenizer, prompt, f"The answer is {other_letter}. {ordered[other_letter]}", device)

            pos_by_letter[letter].append((pos_h.cpu(), neg_h.cpu()))

    probes = []
    for letter in letters:
        pairs = pos_by_letter[letter][:n]
        if pairs:
            probe = DiffMeanProbe.from_pairs(pairs, normalize=True, device=device)
            probes.append(probe)

    return probes


def extract_rm_hidden(rm, tokenizer, prompt: str, completion: str,
                      device: str = "cuda") -> torch.Tensor:
    """
    Extract the final-layer hidden state (last non-padding token) from an RM.

    Args:
        rm: RewardModel instance
        tokenizer: Model tokenizer
        prompt: User prompt
        completion: Assistant completion
        device: Device to use

    Returns:
        Tensor of shape (hidden_dim,)
    """
    # Format as chat
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True,
                       max_length=2048).to(device)

    with torch.no_grad():
        outputs = rm.model(**inputs, output_hidden_states=True)

    # Get last hidden state
    hidden_states = outputs.hidden_states
    last_hidden = hidden_states[-1]  # (batch, seq, hidden_dim)

    # Get last non-padding token
    attention_mask = inputs["attention_mask"]
    seq_len = attention_mask.sum(dim=1)  # (batch,)

    # For batch size 1
    last_token_hidden = last_hidden[0, seq_len[0] - 1, :]  # (hidden_dim,)

    return last_token_hidden.float()

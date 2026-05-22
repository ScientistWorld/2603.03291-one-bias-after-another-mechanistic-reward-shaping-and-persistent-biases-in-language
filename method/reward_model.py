"""
Reward Model wrapper for loading and running reward models.

Supports Skywork, AllenAI, and DeBERTa reward models.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from typing import Optional, Tuple, List, Union
import os


class RewardModel:
    """
    Wrapper for reward models that supports hidden state extraction and
    reward computation with optional probe nulling.
    """

    def __init__(self, model_name_or_path: str, device: str = "cuda",
                 torch_dtype: torch.dtype = torch.bfloat16):
        self.device = device
        self.model_name = model_name_or_path

        print(f"Loading reward model: {model_name_or_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)

        # Determine model type and load accordingly
        if "deberta" in model_name_or_path.lower() or "openassistant" in model_name_or_path.lower():
            # DeBERTa-based reward model (different architecture)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path, trust_remote_code=True, torch_dtype=torch_dtype
            )
            self.model_type = "deberta"
        else:
            # Transformer-based reward model (Skywork, AllenAI, etc.)
            # Load as AutoModelForSequenceClassification to get the score layer
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path, trust_remote_code=True, torch_dtype=torch_dtype,
                num_labels=1
            )
            self.model_type = "sequence_classification"

        self.model.to(device)
        self.model.eval()

        # Determine hidden dimension
        self.hidden_dim = self.model.config.hidden_size

        print(f"Model type: {self.model_type}, hidden_dim: {self.hidden_dim}")

    @torch.no_grad()
    def score(self, prompt: str, completion: str,
              nuller=None) -> Tuple[float, Optional[torch.Tensor]]:
        """
        Compute the reward score for a (prompt, completion) pair.

        Args:
            prompt: User prompt
            completion: Assistant completion
            nuller: Optional MultiProbeNuller for debiasing

        Returns:
            Tuple of (reward_score, last_token_hidden_state)
            If nuller is provided, returns debiased reward
        """
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

        inputs = self.tokenizer(text, return_tensors="pt", padding=True,
                               truncation=True, max_length=4096).to(self.device)

        if self.model_type == "deberta":
            if nuller is not None:
                raise NotImplementedError(
                    "DeBERTa reward intervention is not implemented in this reproduction; "
                    "use a decoder-style sequence-classification reward model."
                )
            outputs = self.model(**inputs)
            reward = outputs.logits.squeeze(-1).item()
            return reward, None
        else:
            # Sequence classification model: extract hidden states and apply score
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states[-1]  # Last layer

            # Get last non-padding token
            attention_mask = inputs["attention_mask"]
            seq_len = attention_mask.sum(dim=1)[0]
            last_hidden = hidden_states[0, seq_len - 1, :]  # (hidden_dim,)

            # Apply null-space projection if provided
            if nuller is not None:
                last_hidden = nuller.null(last_hidden.unsqueeze(0)).squeeze(0)

            # Apply the score/reward projection layer
            # For AutoModelForSequenceClassification, the model has a 'score' attribute
            if hasattr(self.model, 'score'):
                # It's a Qwen3ForSequenceClassification or similar
                dtype = self.model.score.weight.dtype if hasattr(self.model.score, "weight") else last_hidden.dtype
                reward_tensor = self.model.score(last_hidden.to(dtype).unsqueeze(0))
            elif hasattr(self.model, 'classifier'):
                dtype = self.model.classifier.weight.dtype if hasattr(self.model.classifier, "weight") else last_hidden.dtype
                reward_tensor = self.model.classifier(last_hidden.to(dtype).unsqueeze(0))
            else:
                raise NotImplementedError(
                    f"Unsupported reward head for {type(self.model).__name__}; "
                    "expected a sequence-classification model with 'score' or 'classifier'."
                )

            reward = reward_tensor.item()

        return reward, last_hidden.float()

    @torch.no_grad()
    def score_batch(self, pairs: List[Tuple[str, str]],
                    nuller=None) -> List[float]:
        """
        Compute rewards for a batch of (prompt, completion) pairs.

        Args:
            pairs: List of (prompt, completion) tuples
            nuller: Optional MultiProbeNuller for debiasing

        Returns:
            List of reward scores
        """
        rewards = []
        for prompt, completion in pairs:
            r, _ = self.score(prompt, completion, nuller)
            rewards.append(r)
        return rewards

    def extract_hidden(self, prompt: str, completion: str) -> torch.Tensor:
        """Extract the final-layer hidden state for the last token."""
        _, h = self.score(prompt, completion, nuller=None)
        return h if h is not None else torch.zeros(self.hidden_dim, device=self.device)


def load_rm(model_path: str, device: str = "cuda") -> RewardModel:
    """Load a reward model from a local path or HuggingFace model ID."""
    return RewardModel(model_path, device=device)

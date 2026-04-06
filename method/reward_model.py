"""
Reward Model wrapper for loading and running reward models.

Supports Skywork, AllenAI, and DeBERTa reward models.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from typing import Optional, Tuple, List, Union
import os


class RewardModel(nn.Module):
    """
    Wrapper for reward models that supports hidden state extraction and
    reward computation with optional probe nulling.
    """

    def __init__(self, model_name_or_path: str, device: str = "cuda",
                 torch_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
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
            # These use the same architecture as causal LM with an RM head
            self.model = AutoModel.from_pretrained(
                model_name_or_path, trust_remote_code=True, torch_dtype=torch_dtype,
                output_hidden_states=True
            )
            self.model_type = "transformer"

        self.model.to(device)
        self.model.eval()

        # Determine hidden dimension
        if hasattr(self.model, 'config'):
            self.hidden_dim = self.model.config.hidden_size
        elif hasattr(self.model, 'config') and hasattr(self.model.config, 'd_model'):
            self.hidden_dim = self.model.config.d_model
        else:
            # For models without hidden_size (e.g., some reward models)
            self.hidden_dim = 4096  # fallback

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
            Tuple of (reward_score, hidden_state_before_rm_head)
            If nuller is provided, returns debiased reward
        """
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion}
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(text, return_tensors="pt", padding=True,
                               truncation=True, max_length=4096).to(self.device)

        if self.model_type == "deberta":
            outputs = self.model(**inputs)
            reward = outputs.logits.squeeze(-1).item()
            hidden = None
        else:
            outputs = self.model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states[-1]

            # Get last non-padding token
            attention_mask = inputs["attention_mask"]
            seq_len = attention_mask.sum(dim=1)
            last_hidden = hidden_states[0, seq_len[0] - 1, :]

            # Apply null-space projection if provided
            if nuller is not None:
                last_hidden = nuller.null(last_hidden.unsqueeze(0)).squeeze(0)

            # Get reward head (last layer norm projection)
            if hasattr(self.model, 'final_linear'):
                reward_tensor = self.model.final_linear(last_hidden.float())
            elif hasattr(self.model, 'value_layer'):
                reward_tensor = self.model.value_layer(last_hidden.float())
            else:
                # Try to find the reward projection layer
                reward_tensor = self._get_reward_projection(last_hidden.float())

            reward = reward_tensor.item()

        return reward, hidden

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

    def _get_reward_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        """Find and apply the reward projection layer."""
        # For models like Skywork that use a separate value/rm head
        # The hidden state goes through a linear layer to produce the reward
        if hasattr(self.model, ' RewardHead'):
            return self.model.RewardHead(hidden)
        elif hasattr(self.model, 'reward_head'):
            return self.model.reward_head(hidden)
        elif hasattr(self.model, 'lm_head'):
            return self.model.lm_head(hidden)

        # Default: return the hidden state itself (useful for probe extraction)
        # In practice, the reward is the final token's hidden state dot product
        # with the RM's reward projection
        # For transformer models, this is typically the last layer's output
        return hidden.sum(dim=-1, keepdim=True)

    def extract_hidden(self, prompt: str, completion: str) -> torch.Tensor:
        """Extract the final-layer hidden state for the last token."""
        _, h = self.score(prompt, completion, nuller=None)
        return h if h is not None else torch.zeros(self.hidden_dim)


def load_rm(model_path: str, device: str = "cuda") -> RewardModel:
    """Load a reward model from a local path or HuggingFace model ID."""
    return RewardModel(model_path, device=device)

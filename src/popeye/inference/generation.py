
"""Autoregressive generation for the POPEYE Gym Advisor LLM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..modeling.model import PopeyeForCausalLM


def _filter_logits(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Apply Top-K and Top-P filtering to next-token logits."""

    # Top-K filtering.
    if top_k is not None:
        threshold = torch.topk(
            logits,
            k=min(top_k, logits.size(-1)),
            dim=-1
        ).values[..., -1, None]

        logits = logits.masked_fill(
            logits < threshold,
            float("-inf")
        )

    # Top-P (nucleus) filtering.
    if top_p < 1.0:

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1
        )

        sorted_probs = F.softmax(sorted_logits, dim=-1)

        cumulative_probs = sorted_probs.cumsum(dim=-1)

        # Remove tokens beyond the probability threshold.
        sorted_indices_to_remove = cumulative_probs > top_p

        # Keep the first token that crosses the threshold.
        sorted_indices_to_remove[..., 1:] = (
            sorted_indices_to_remove[..., :-1].clone()
        )

        sorted_indices_to_remove[..., 0] = False

        # Restore original vocabulary ordering.
        indices_to_remove = torch.zeros_like(
            sorted_indices_to_remove
        ).scatter(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove
        )

        logits = logits.masked_fill(
            indices_to_remove,
            float("-inf")
        )

    return logits


def generate(
    model: PopeyeForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 100,
    do_sample: bool = True,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float = 0.9,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    stop_on_eos: bool = True,
) -> torch.Tensor:
    """
    Generate tokens autoregressively using KV caching.

    Args:
        model:
            Trained PopeyeForCausalLM model.

        input_ids:
            Prompt token IDs of shape (batch, prompt_length).
            Prompts must be equal-length and unpadded.

        max_new_tokens:
            Maximum number of tokens to generate.

        do_sample:
            False = greedy decoding.
            True = probabilistic sampling.

        temperature:
            Controls sampling randomness.

        top_k:
            Restrict sampling to the K most likely tokens.

        top_p:
            Nucleus sampling probability threshold.

        eos_token_id:
            End-of-sequence token. Defaults to model config.

        pad_token_id:
            Padding token. Defaults to model config.

        stop_on_eos:
            Stop generation when EOS is produced.

    Returns:
        Tensor containing prompt tokens and generated tokens.
        Shape: (batch, prompt_length + generated_length).
    """

    config = model.config

    # =================================================
    # 1. Validate inputs
    # =================================================

    if input_ids.ndim != 2:
        raise ValueError(
            "input_ids must have shape (batch, sequence_length)."
        )

    if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
        raise ValueError("Input batch and prompt cannot be empty.")

    if input_ids.dtype == torch.bool or input_ids.is_floating_point() or input_ids.is_complex():
        raise TypeError("input_ids must contain integer token IDs.")

    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool):
        raise ValueError("max_new_tokens must be an integer.")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative.")

    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    if top_k is not None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer or None.")

        if top_k > config.vocab_size:
            raise ValueError("top_k cannot exceed vocabulary size.")

    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1].")

    if input_ids.min().item() < 0 or input_ids.max().item() >= config.vocab_size:
        raise ValueError("Input contains token IDs outside the vocabulary.")

    # Resolve special tokens.
    if eos_token_id is None:
        eos_token_id = config.eos_id

    if pad_token_id is None:
        pad_token_id = config.pad_id

    if eos_token_id is not None:
        if not 0 <= eos_token_id < config.vocab_size:
            raise ValueError("Invalid EOS token ID.")

    if pad_token_id is not None:
        if not 0 <= pad_token_id < config.vocab_size:
            raise ValueError("Invalid PAD token ID.")

    if (
        eos_token_id is not None
        and pad_token_id is not None
        and eos_token_id == pad_token_id
    ):
        raise ValueError("EOS and PAD token IDs must differ.")

    if stop_on_eos and eos_token_id is not None:
        if input_ids.shape[0] > 1 and pad_token_id is None:
            raise ValueError(
                "Batch generation with EOS stopping requires a PAD token ID."
            )

    if pad_token_id is not None and (input_ids == pad_token_id).any():
        raise ValueError(
            "Prompts must be unpadded. Pass equal-length, unpadded sequences."
        )

    prompt_length = input_ids.shape[1]

    if prompt_length + max_new_tokens > config.context_size:
        raise ValueError(
            "Prompt plus max_new_tokens exceeds model context_size."
        )

    # Check model and input devices.
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        raise ValueError("Model has no parameters.")

    if input_ids.device != model_device:
        raise ValueError(
            "input_ids and model must be on the same device."
        )

    input_ids = input_ids.long()

    if max_new_tokens == 0:
        return input_ids.clone()

    # =================================================
    # 2. Prepare model for inference
    # =================================================

    was_training = model.training

    sequences = input_ids.clone()

    try:
        model.eval()

        with torch.inference_mode():

            # Process the complete prompt once.
            output = model(
                input_ids,
                use_cache=True
            )

            kv_caches = output.kv_caches

            if kv_caches is None:
                raise RuntimeError(
                    "Model did not return KV caches."
                )

            next_token_logits = output.logits[:, -1, :].float()

            batch_size = input_ids.shape[0]

            finished = torch.zeros(
                batch_size,
                dtype=torch.bool,
                device=input_ids.device
            )

            # =============================================
            # 3. Autoregressive generation loop
            # =============================================

            for step in range(max_new_tokens):

                if not torch.isfinite(next_token_logits).all():
                    raise RuntimeError(
                        "Model produced non-finite generation logits."
                    )

                # Greedy decoding or probabilistic sampling.
                if do_sample:

                    scaled_logits = next_token_logits / temperature

                    filtered_logits = _filter_logits(
                        scaled_logits,
                        top_k=top_k,
                        top_p=top_p
                    )

                    probabilities = F.softmax(
                        filtered_logits,
                        dim=-1
                    )

                    next_tokens = torch.multinomial(
                        probabilities,
                        num_samples=1
                    ).squeeze(-1)

                else:

                    next_tokens = torch.argmax(
                        next_token_logits,
                        dim=-1
                    )

                # =========================================
                # 4. Handle EOS
                # =========================================

                if stop_on_eos and eos_token_id is not None:

                    # Previously finished sequences receive PAD.
                    if finished.any():

                        next_tokens = torch.where(
                            finished,
                            torch.full_like(next_tokens, pad_token_id),
                            next_tokens
                        )

                    # Update finished sequence states.
                    finished = finished | (
                        next_tokens == eos_token_id
                    )

                # Append generated token.
                sequences = torch.cat(
                    [
                        sequences,
                        next_tokens.unsqueeze(1)
                    ],
                    dim=1
                )

                # Stop when every sequence has finished.
                if stop_on_eos and eos_token_id is not None:
                    if finished.all():
                        break

                # No need for another forward pass after final token.
                if step + 1 == max_new_tokens:
                    break

                # =========================================
                # 5. Process only the newly generated token
                # =========================================

                output = model(
                    next_tokens.unsqueeze(1),
                    kv_caches=kv_caches,
                    use_cache=True
                )

                kv_caches = output.kv_caches

                if kv_caches is None:
                    raise RuntimeError(
                        "Model failed to update KV caches."
                    )

                next_token_logits = output.logits[:, -1, :].float()

    finally:
        # Restore original model training/evaluation state.
        model.train(was_training)

    return sequences

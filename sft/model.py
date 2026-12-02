from __future__ import annotations

from functools import partial
from typing import Any

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy


def wrap_frozen_encoder_no_grad(module: torch.nn.Module, name: str) -> None:
    """Run a strictly frozen VPM/APM without retaining an autograd graph."""
    if any(param.requires_grad for param in module.parameters()):
        raise RuntimeError(f"{name} must remain strictly frozen")
    original_forward = module.forward

    def forward_no_grad(*args: Any, **kwargs: Any) -> Any:
        with torch.no_grad():
            return original_forward(*args, **kwargs)

    module.forward = forward_no_grad


def _wrap_model_fsdp(model: torch.nn.Module, device: torch.device) -> FSDP:
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

    layer_classes = {Qwen3DecoderLayer}
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    layer_classes.add(LlamaDecoderLayer)
    auto_wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls=layer_classes)
    mixed_precision = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    return FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=device,
        use_orig_params=True,
    )


def _marker_ids(tokenizer: Any, text: str) -> list[int]:
    token_id = tokenizer.convert_tokens_to_ids(text)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if token_id is not None and token_id != unk_id:
        return [int(token_id)]
    try:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    except TypeError:
        return [int(x) for x in tokenizer.encode(text)]


def _ensure_delegate_special_token(tokenizer: Any) -> tuple[int, bool]:
    """Ensure delegation is a real, atomic tokenizer special token."""
    marker = "<|delegate|>"
    marker_ids = _marker_ids(tokenizer, marker)
    if (
        len(marker_ids) == 1
        and tokenizer.convert_tokens_to_ids(marker) == marker_ids[0]
        and marker in set(getattr(tokenizer, "all_special_tokens", ()))
    ):
        return marker_ids[0], False
    added = int(
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [marker]},
            replace_additional_special_tokens=False,
        )
    )
    marker_ids = _marker_ids(tokenizer, marker)
    if (
        added not in {0, 1}
        or len(marker_ids) != 1
        or marker not in set(tokenizer.all_special_tokens)
    ):
        raise ValueError(
            f"Failed to add atomic delegate marker {marker!r}: added={added} ids={marker_ids}"
        )
    return marker_ids[0], added == 1


def _resize_and_initialize_delegate_embedding(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    delegate_token_id: int,
    speak_token_id: int,
    reference_token_id: int,
    orthogonal_scale: float,
    initialize_delegate_token: bool,
) -> tuple[int, bool]:
    """Resize the LLM vocabulary and initialize a fresh delegate row from speak.

    The output row starts
    from ``<|speak|>``, while the input row starts from the same vector plus an
    optional direction orthogonal to it, derived from ``<|chunk_eos|>``.
    """
    llm = model.llm if hasattr(model, "llm") else model
    input_embeddings = llm.get_input_embeddings()
    old_vocab_size = int(input_embeddings.weight.shape[0])
    target_vocab_size = len(tokenizer)
    if old_vocab_size != target_vocab_size:
        llm.resize_token_embeddings(target_vocab_size)
        for config in (getattr(model, "config", None), getattr(llm, "config", None)):
            if config is not None and hasattr(config, "vocab_size"):
                config.vocab_size = target_vocab_size

    if not initialize_delegate_token:
        return old_vocab_size, False
    if not 0 <= speak_token_id < old_vocab_size:
        raise ValueError(
            f"Invalid speak token id {speak_token_id} for original vocabulary {old_vocab_size}"
        )
    if not 0 <= reference_token_id < old_vocab_size:
        raise ValueError(
            f"Invalid chunk-eos token id {reference_token_id} for original vocabulary {old_vocab_size}"
        )

    with torch.no_grad():
        input_embeddings = llm.get_input_embeddings()
        output_embeddings = llm.get_output_embeddings()
        if output_embeddings is not None:
            output_embeddings.weight[delegate_token_id].copy_(
                output_embeddings.weight[speak_token_id]
            )
        speak_vector = input_embeddings.weight[speak_token_id].float()
        delegate_vector = speak_vector.clone()
        if orthogonal_scale > 0.0:
            reference_vector = input_embeddings.weight[reference_token_id].float()
            direction = (
                reference_vector
                - (
                    torch.dot(reference_vector, speak_vector)
                    / torch.dot(speak_vector, speak_vector).clamp_min(1e-12)
                )
                * speak_vector
            )
            direction_norm = direction.norm()
            if float(direction_norm) <= 1e-12:
                raise RuntimeError("Could not construct delegate orthogonal initialization")
            delegate_vector = speak_vector + (
                orthogonal_scale * speak_vector.norm() * direction / direction_norm
            )
        input_embeddings.weight[delegate_token_id].copy_(
            delegate_vector.to(input_embeddings.weight.dtype)
        )
    return old_vocab_size, True


def _stream_focal_special_token_ids(tokenizer: Any) -> tuple[int, int, int]:
    token_ids: list[int] = []
    for marker in ("<|listen|>", "<|speak|>", "<|delegate|>"):
        marker_ids = _marker_ids(tokenizer, marker)
        if len(marker_ids) != 1:
            raise ValueError(
                f"Stream focal marker {marker!r} must encode to one token, got {marker_ids}"
            )
        token_ids.append(marker_ids[0])
    if len(set(token_ids)) != len(token_ids):
        raise ValueError(f"Stream focal markers must have distinct token ids: {token_ids}")
    return token_ids[0], token_ids[1], token_ids[2]

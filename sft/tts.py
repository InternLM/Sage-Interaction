"""Training-only voice adapters. Preserve native MiniCPM-o checkpoint keys."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers.modeling_outputs import CausalLMOutputWithPast

IGNORE_INDEX = -100


@dataclass
class VoiceCausalLMOutput(CausalLMOutputWithPast):
    # FSDP rebuilds dataclass outputs during tensor traversal. Extra dictionary
    # keys attached to the original HF output would be silently discarded.
    voice_ce_sum: torch.Tensor | None = None
    voice_stats: torch.Tensor | None = None


def collect_voice_targets(features, batch, collator):
    """Map complete replies to *input* positions, not pre-shifted CE positions.

    Intermediate speech chunks may be marked truncated;
    inspect their real chunk terminators instead of reusing that flag.
    """
    records = {
        (int(r["row_idx"]), int(r["local_turn_index"])): r for r in batch.get("turn_records", [])
    }
    targets, skipped = [], 0
    for row_idx, feature in enumerate(features):
        if not feature.get("voice_targets"):
            continue
        ids = batch["input_ids"][row_idx].tolist()
        groups = defaultdict(list)
        for local_idx, turn in enumerate(feature["turns"]):
            if (
                turn.get("action") == "speak"
                and turn.get("text_chunked")
                and turn.get("synthetic_event") != "delegate_acknowledgement"
            ):
                groups[int(turn["source_turn_index"])].append((local_idx, turn))
        for target in feature["voice_targets"]:
            chunks = groups.get(target["turn_index"], [])
            if not chunks:
                raise ValueError(f"no spoken text chunks for voice target: {target['turn_index']}")
            positions = []
            complete = True
            if [t["text_chunk_index"] for _, t in chunks] != list(range(len(chunks))):
                raise ValueError("voice text chunks are out of order")
            if any(t["text_chunk_count"] != len(chunks) for _, t in chunks):
                raise ValueError("voice text chunks are incomplete")
            for local_idx, turn in chunks:
                record = records.get((row_idx, local_idx))
                if record is None:
                    complete = False
                    break
                action_pos = int(record["label_pos"]) + 1
                if ids[action_pos] != collator.speak_id:
                    raise ValueError("voice condition position is not a speak action")
                unit_end = collator._find_token(ids, collator.unit_end_id, action_pos + 1, len(ids))
                end = unit_end if unit_end >= 0 else len(ids)
                chunk_end = collator._find_token(ids, collator.chunk_eos_id, action_pos + 1, end)
                if chunk_end < 0:
                    complete = False
                    break
                expected = collator.tokenizer.encode(
                    turn["assistant_content"][len("<|speak|>") :], add_special_tokens=False
                )
                if ids[action_pos + 1 : chunk_end + 1] != list(expected):
                    raise ValueError("voice condition differs from the source text chunk")
                if turn["text_chunk_is_final"] and ids[chunk_end - 1] != collator.turn_eos_id:
                    raise ValueError("voice reply is missing final turn_eos")
                positions.extend(range(action_pos + 1, chunk_end))
            if not complete:
                skipped += 1
                continue
            if "condition_tokens" in target and len(positions) != target["condition_tokens"]:
                raise ValueError("voice condition length differs from prepared text tokens")
            targets.append({"row_idx": row_idx, "positions": positions, "codes": target["codes"]})
    return targets, skipped


def tts_weight_map(path):
    from safetensors import safe_open

    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as handle:
            weights = dict.fromkeys(handle.keys(), "model.safetensors")
    return {key: value for key, value in weights.items() if key.startswith("tts.")}


def load_tts_weights(model, checkpoint, base_model):
    """Restore all TTS tensors, never mix partially saved TTS with base weights."""
    from safetensors import safe_open

    if not hasattr(model, "tts"):
        model.tts = model.init_tts_module().to(dtype=next(model.llm.parameters()).dtype)
    weights = tts_weight_map(checkpoint)
    source = Path(checkpoint)
    if not weights:
        source = Path(base_model)
        weights = tts_weight_map(source)
    destination = model.tts.state_dict()
    expected = {"tts." + key for key in destination}
    if set(weights) != expected:
        raise ValueError(
            f"incomplete TTS weights in {source}: "
            f"missing={sorted(expected - set(weights))[:8]}, "
            f"extra={sorted(set(weights) - expected)[:8]}"
        )
    by_shard = defaultdict(list)
    for key, shard in weights.items():
        by_shard[shard].append(key)
    with torch.no_grad():
        for shard, keys in by_shard.items():
            with safe_open(source / shard, framework="pt", device="cpu") as handle:
                for key in keys:
                    tensor = handle.get_tensor(key)
                    target = destination[key.removeprefix("tts.")]
                    if tensor.shape != target.shape:
                        raise ValueError(
                            f"TTS shape mismatch: {key}: {tensor.shape} != {target.shape}"
                        )
                    target.copy_(tensor)
    model.config.init_tts = True
    return str(source), len(weights)


def enable_tts_training(model, *, gradient_checkpointing=False):
    tts = model.tts
    if tts.num_vq != 1 or tts.condition_type != "hidden_text_merge":
        raise ValueError("voice SFT supports num_vq=1 and hidden_text_merge only")
    tts.requires_grad_(False)
    for module in (tts.projector_semantic, tts.emb_text, tts.emb_code, tts.model, tts.head_code):
        module.requires_grad_(True)
    # inputs_embeds bypasses this unused Llama vocabulary embedding.
    tts.model.embed_tokens.requires_grad_(False)
    if gradient_checkpointing:
        tts.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    tts.model.config.use_cache = False
    model._voice_sft_enabled = True


def voice_ce(tts, conditions):
    """One padded TTS call on every rank, including ranks with zero voice data.

    Each condition is (actual text ids, detached final LLM states, speech codes).
    Audio BOS predicts code[0]; the final code predicts the speech EOS.
    """
    device, dtype = tts.emb_text.weight.device, tts.emb_text.weight.dtype
    num_replies = len(conditions)
    if not conditions:
        conditions = [
            (
                torch.tensor([tts.audio_bos_token_id], device=device),
                torch.zeros(1, tts.config.llm_dim, device=device, dtype=dtype),
                [],
            )
        ]
    sequences, labels = [], []
    for ids, hidden, codes in conditions:
        ids = ids.to(device=device, dtype=torch.long)
        semantic = F.normalize(tts.projector_semantic(hidden.detach().to(dtype=dtype)), p=2, dim=-1)
        text = tts.emb_text(ids) + semantic
        bos = tts.emb_text(torch.tensor([tts.audio_bos_token_id], device=device))
        code_ids = torch.as_tensor(codes, device=device, dtype=torch.long)
        audio = tts.emb_code[0](code_ids)
        sequence = torch.cat((text, bos, audio), dim=0)
        if len(sequence) > tts.config.max_position_embeddings:
            raise ValueError("voice target exceeds TTS context; never truncate target audio")
        target = torch.full((len(sequence),), IGNORE_INDEX, device=device, dtype=torch.long)
        if num_replies:
            target[len(text) :] = torch.cat(
                (code_ids, code_ids.new_tensor([tts.num_audio_tokens - 1]))
            )
        sequences.append(sequence)
        labels.append(target)
    inputs = pad_sequence(sequences, batch_first=True)
    targets = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    lengths = torch.tensor([len(seq) for seq in sequences], device=device)
    attention_mask = torch.arange(inputs.shape[1], device=device)[None, :] < lengths[:, None]
    positions = torch.arange(inputs.shape[1], device=device)[None, :].expand(len(sequences), -1)
    outputs = tts.model(
        inputs_embeds=inputs,
        attention_mask=attention_mask,
        position_ids=positions,
        use_cache=False,
        return_dict=True,
    )
    active = targets.ne(IGNORE_INDEX)
    logits = tts.head_code[0](outputs.last_hidden_state[active]).float()
    # sum reduction yields differentiable zero for the dummy/empty selection.
    ce_sum = F.cross_entropy(logits, targets[active], reduction="sum")
    return ce_sum, active.sum(), num_replies


def install_voice_forward(model):
    """Keep native save_pretrained/auto_map and state keys; patch only this instance."""
    original = model.forward

    def forward(self, data, **kwargs):
        targets = data.get("voice_targets")
        if targets is None:
            return original(data=data, **kwargs)
        clean_data = {k: v for k, v in data.items() if k not in ("voice_targets", "voice_skipped")}
        conditions = []

        def capture(_module, _inputs, hidden):
            for target in targets:
                row, pos = target["row_idx"], target["positions"]
                conditions.append(
                    (clean_data["input_ids"][row, pos], hidden[row, pos].detach(), target["codes"])
                )

        # Capture only selected final-layer states, not every layer's activations.
        hook = self.llm.model.norm.register_forward_hook(capture) if targets else None
        try:
            outputs = original(data=clean_data, **kwargs)
        finally:
            if hook is not None:
                hook.remove()
        if len(conditions) != len(targets):
            raise RuntimeError("failed to capture final LLM states for voice supervision")
        ce_sum, token_count, replies = voice_ce(self.tts, conditions)
        stats = torch.stack(
            (
                ce_sum.detach().double(),
                token_count.double(),
                ce_sum.new_tensor(replies, dtype=torch.float64),
                ce_sum.new_tensor(data.get("voice_skipped", 0), dtype=torch.float64),
            )
        )
        return VoiceCausalLMOutput(**outputs, voice_ce_sum=ce_sum, voice_stats=stats)

    model.forward = MethodType(forward, model)


def suppress_empty_voice_step(model, accumulated_tokens):
    """Avoid Adam momentum/weight decay updates on an all-text accumulation window."""
    if accumulated_tokens == 0:
        for parameter in model.tts.parameters():
            parameter.grad = None


def collect_unified_tts_targets(
    features: Sequence[dict[str, Any]], batch: dict[str, Any], collator: Any
) -> tuple[list[dict[str, Any]], int]:
    """Resolve every complete reference reply to final-LLM input positions."""
    native_targets: list[dict[str, Any]] = []
    native_skipped = 0
    if any(feature.get("voice_targets") for feature in features):
        native_targets, native_skipped = collect_voice_targets(features, batch, collator)

    records = defaultdict(list)
    for record in batch.get("turn_records", []):
        records[int(record["row_idx"])].append(record)
    input_ids = batch["input_ids"]
    tts_bos_id = collator.tokenizer.convert_tokens_to_ids("<|tts_bos|>")
    tts_eos_id = collator.tokenizer.convert_tokens_to_ids("<|tts_eos|>")
    chunk_eos_id = collator.tokenizer.convert_tokens_to_ids("<|chunk_eos|>")
    targets: list[dict[str, Any]] = []
    skipped = 0

    for row_index, feature in enumerate(features):
        row_targets = feature.get("_tts_targets") or []
        if not row_targets:
            continue
        ids = [int(token) for token in input_ids[row_index].tolist()]
        schema = str(feature.get("_data_schema") or "duplex")
        for target in row_targets:
            positions: list[int] = []
            if schema == "chat":
                bos_positions = [index for index, token in enumerate(ids) if token == tts_bos_id]
                eos_positions = [index for index, token in enumerate(ids) if token == tts_eos_id]
                if bos_positions and eos_positions:
                    bos = bos_positions[-1]
                    eos = next((index for index in eos_positions if index > bos), -1)
                    if eos > bos + 1:
                        positions = list(range(bos + 1, eos))
            else:
                turn_index = int(target.get("turn_index", 0))
                candidates = [
                    record
                    for record in records[row_index]
                    if record.get("gold_action") == "speak"
                    and int(record.get("original_turn_index", record.get("turn_index", -1)))
                    == turn_index
                    and not record.get("truncated")
                ]
                if candidates:
                    candidates.sort(key=lambda record: int(record.get("local_turn_index", 0)))
                    chunked = [record for record in candidates if record.get("text_chunked")]
                    if chunked:
                        indices = [int(record.get("text_chunk_index", -1)) for record in chunked]
                        count = int(chunked[0].get("text_chunk_count", 0))
                        if indices != list(range(count)) or not bool(
                            chunked[-1].get("text_chunk_is_final")
                        ):
                            candidates = []
                    for record in candidates:
                        action_input_position = int(record["label_pos"]) + 1
                        end = next(
                            (
                                index
                                for index in range(action_input_position + 1, len(ids))
                                if ids[index] == chunk_eos_id
                            ),
                            -1,
                        )
                        if end <= action_input_position + 1:
                            positions = []
                            break
                        # Exclude chunk_eos; retain the final turn_eos, matching
                        # the established voice sidecar condition convention.
                        positions.extend(range(action_input_position + 1, end))
            expected_count = target.get("condition_tokens")
            if not positions or (
                expected_count is not None and len(positions) != int(expected_count)
            ):
                skipped += 1
                continue
            targets.append({"row_idx": row_index, "positions": positions, "codes": target["codes"]})
    return native_targets + targets, native_skipped + skipped

from __future__ import annotations

from collections.abc import Sequence

import torch
from collators import IGNORE_INDEX


def _weighted_ce_loss(
    logits: torch.Tensor, labels: torch.Tensor, loss_weights: torch.Tensor | None
) -> torch.Tensor:
    labels = labels.to(logits.device).long()
    flat_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    mask = labels.reshape(-1) != IGNORE_INDEX
    if not bool(mask.any()):
        return logits.sum() * 0.0
    if loss_weights is None:
        return flat_loss[mask].mean()
    weights = loss_weights.to(logits.device).float().reshape(-1)
    return (flat_loss * weights)[mask].sum() / weights[mask].sum().clamp_min(1.0)


def _three_action_aux_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    listen_token_id: int,
    speak_token_id: int,
    delegate_token_id: int,
    class_weights: Sequence[float],
) -> torch.Tensor:
    labels = labels.to(logits.device).long()
    action_ids = (int(listen_token_id), int(speak_token_id), int(delegate_token_id))
    action_mask = labels.eq(action_ids[0]) | labels.eq(action_ids[1]) | labels.eq(action_ids[2])
    if not bool(action_mask.any()):
        return logits.sum() * 0.0
    action_labels = labels[action_mask]
    targets = torch.zeros_like(action_labels)
    targets[action_labels.eq(action_ids[1])] = 1
    targets[action_labels.eq(action_ids[2])] = 2
    action_logits = logits[action_mask][:, list(action_ids)].float()
    weights = torch.tensor(class_weights, dtype=action_logits.dtype, device=action_logits.device)
    return torch.nn.functional.cross_entropy(action_logits, targets, weight=weights)


def _stream_focal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    special_token_ids: Sequence[int],
    *,
    gamma: float = 2.0,
    auto_alpha: bool = True,
    delegate_weight: float = 1.0,
    delegate_payload_weight: float = 1.0,
    delegate_payload_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Streamo focal loss adapted to MiniCPM-o's pre-shifted labels.

    Ordinary supervised assistant tokens keep unit-weight cross entropy. Only
    ``<|listen|>``, ``<|speak|>``, and ``<|delegate|>`` targets receive the
    focal factor and the per-micro-batch inverse-frequency alpha used by
    Streamo. Independent delegate action/payload multipliers default to one;
    the payload mask comes from the collator's supervised JSON spans.
    """
    labels = labels.to(logits.device).long()
    mask = labels != IGNORE_INDEX
    if not mask.any():
        return logits.sum() * 0.0

    masked_logits = logits[mask]
    masked_labels = labels[mask]
    ce_loss = torch.nn.functional.cross_entropy(masked_logits, masked_labels, reduction="none")

    is_special = torch.zeros_like(masked_labels, dtype=torch.bool)
    for token_id in special_token_ids:
        is_special |= masked_labels == int(token_id)

    weights = torch.ones_like(ce_loss, dtype=torch.float32)
    if is_special.any():
        probs = torch.softmax(masked_logits, dim=-1)
        row_indices = torch.arange(masked_labels.numel(), device=logits.device)
        pt = probs[row_indices, masked_labels]
        focal_weight = torch.pow(1.0 - pt, gamma)

        if auto_alpha:
            special_targets = masked_labels[is_special]
            unique_tokens, counts = torch.unique(special_targets, return_counts=True)
            total_count = counts.sum().float()
            alphas = (total_count / counts.float()) / len(unique_tokens)
            token_alphas = torch.ones_like(masked_labels, dtype=torch.float32)
            for token_id, alpha in zip(unique_tokens, alphas):
                token_alphas[masked_labels == token_id] = alpha
            weights[is_special] = token_alphas[is_special] * focal_weight[is_special].float()
        else:
            weights[is_special] = focal_weight[is_special].float()

    weights[masked_labels.eq(int(special_token_ids[2]))] *= delegate_weight
    if delegate_payload_mask is not None:
        payload = delegate_payload_mask.to(device=logits.device, dtype=torch.bool)[mask]
        weights[payload & ~is_special] *= delegate_payload_weight

    # Match Streamo: normalize by all supervised tokens, not by weight sum.
    return (weights * ce_loss.float()).sum() / mask.sum()

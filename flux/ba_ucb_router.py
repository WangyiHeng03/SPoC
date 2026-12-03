"""Final SPoC blockwise relevance-uncertainty routing.

Reweight selected image K/V tokens in single-stream blocks, using fine and
coarse spatial tiles. The dense attention kernel remains unchanged.
"""

from __future__ import annotations
import math
import weakref
from typing import Optional
import torch

_BLOCK_ASSIGNMENT_CACHE: dict[
    tuple[int, str, int | None],
    tuple[
        weakref.ReferenceType[torch.Tensor] | None,
        int,
        tuple[int, ...] | None,
        tuple[int, ...] | None,
        int | None,
        torch.Tensor,
        int,
    ],
] = {}


def _tensor_version(tensor: torch.Tensor) -> int | None:
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def ba_ucb_layer_is_enabled(layer_name: Optional[str]) -> bool:
    if layer_name is None:
        return False
    layer_name = str(layer_name)
    return layer_name.startswith("single_")


def assign_ba_ucb_blocks(
    image_positions: Optional[torch.Tensor], image_seq_len: int, block_size: int
) -> tuple[torch.Tensor, int]:
    if image_seq_len <= 0:
        return (torch.empty(0, dtype=torch.long), 0)
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if image_positions is None or int(image_positions.shape[0]) != int(image_seq_len):
        block_ids = torch.arange(image_seq_len, dtype=torch.long) // block_size
        return (block_ids, int(block_ids[-1].item()) + 1)
    positions = image_positions.detach().to(dtype=torch.long, device="cpu")
    if positions.ndim != 2 or positions.shape[1] < 2:
        raise ValueError(
            f"image_positions must have shape [tokens, >=2], got {tuple(positions.shape)}"
        )
    rows = positions[:, 0] - positions[:, 0].min()
    cols = positions[:, 1] - positions[:, 1].min()
    block_rows = torch.div(rows, block_size, rounding_mode="floor")
    block_cols = torch.div(cols, block_size, rounding_mode="floor")
    block_width = int(block_cols.max().item()) + 1
    raw_block_ids = block_rows * block_width + block_cols
    (_, block_ids) = torch.unique(raw_block_ids, sorted=True, return_inverse=True)
    return (block_ids.to(dtype=torch.long), int(block_ids.max().item()) + 1)


def _cached_ba_ucb_blocks(
    image_positions: Optional[torch.Tensor],
    image_seq_len: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    cache_key = (int(block_size), device.type, device.index)
    cached = _BLOCK_ASSIGNMENT_CACHE.get(cache_key)
    shape = (
        None
        if image_positions is None
        else tuple((int(dim) for dim in image_positions.shape))
    )
    stride = (
        None
        if image_positions is None
        else tuple((int(value) for value in image_positions.stride()))
    )
    version = None if image_positions is None else _tensor_version(image_positions)
    if cached is not None:
        (
            cached_positions,
            cached_seq_len,
            cached_shape,
            cached_stride,
            cached_version,
            block_ids,
            block_count,
        ) = cached
        same_positions = (
            image_positions is None
            if cached_positions is None
            else cached_positions() is image_positions
        )
        if (
            same_positions
            and cached_seq_len == int(image_seq_len)
            and (cached_shape == shape)
            and (cached_stride == stride)
            and (cached_version == version)
        ):
            return (block_ids, block_count)
    (block_ids, block_count) = assign_ba_ucb_blocks(
        image_positions, image_seq_len, block_size
    )
    block_ids = block_ids.to(device=device, dtype=torch.long)
    _BLOCK_ASSIGNMENT_CACHE[cache_key] = (
        None if image_positions is None else weakref.ref(image_positions),
        int(image_seq_len),
        shape,
        stride,
        version,
        block_ids,
        block_count,
    )
    return (block_ids, block_count)


def _block_key_stats(
    image_key: torch.Tensor,
    block_ids: torch.Tensor,
    block_count: int,
    eps: float,
    image_key_square: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    image_key = image_key.float()
    (batch, image_seq_len, heads, dim) = image_key.shape
    x = image_key.permute(0, 2, 1, 3)
    block_ids = block_ids.to(device=image_key.device, dtype=torch.long)
    index = block_ids.view(1, 1, image_seq_len, 1).expand(
        batch, heads, image_seq_len, dim
    )
    sums = torch.zeros(
        batch, heads, block_count, dim, device=image_key.device, dtype=torch.float32
    )
    sums.scatter_add_(2, index, x)
    square_sums = torch.zeros_like(sums)
    square_x = (
        x * x if image_key_square is None else image_key_square.permute(0, 2, 1, 3)
    )
    square_sums.scatter_add_(2, index, square_x)
    counts = torch.bincount(block_ids, minlength=block_count).to(
        device=image_key.device, dtype=torch.float32
    )
    counts = counts.clamp_min(1.0).view(1, 1, block_count, 1)
    mean = sums / counts
    second_moment = square_sums / counts
    variance = torch.clamp_min(second_moment - mean * mean, 0.0)
    uncertainty = torch.sqrt(variance.mean(dim=-1) + eps)
    return (mean, uncertainty)


def _normalize_scores(scores: torch.Tensor, eps: float) -> torch.Tensor:
    if scores.shape[-1] <= 1:
        return scores
    centered = scores - scores.mean(dim=-1, keepdim=True)
    scale = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
    return centered / scale


def _timestep_gate(
    current_timestep: Optional[float], start: float, full: float
) -> float:
    if current_timestep is None:
        return 1.0
    timestep = float(current_timestep)
    start = float(start)
    full = float(full)
    if start <= full:
        return 1.0 if timestep <= start else 0.0
    if timestep > start:
        return 0.0
    if timestep <= full:
        return 1.0
    return float((start - timestep) / (start - full))


def _selected_image_token_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    text_seq_len: int,
    block_ids: torch.Tensor,
    block_count: int,
    top_k: int,
    beta: float,
    eps: float,
    prepared_inputs: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
) -> torch.Tensor:
    if prepared_inputs is None:
        text_query = query[:, :text_seq_len].float()
        image_query = query[:, text_seq_len:].float()
        image_key = key[:, text_seq_len:].float()
        query_summary = image_query.mean(dim=1)
        image_key_square = None
    else:
        (text_query, image_query, image_key, query_summary, image_key_square) = (
            prepared_inputs
        )
    (batch, image_seq_len, heads, dim) = image_key.shape
    if image_seq_len == 0 or block_count == 0:
        return torch.zeros(batch, 0, heads, 1, device=key.device, dtype=key.dtype)
    (block_mean, uncertainty) = _block_key_stats(
        image_key, block_ids, block_count, eps, image_key_square=image_key_square
    )
    content_score = torch.einsum(
        "bhd,bhcd->bhc", query_summary, block_mean
    ) / math.sqrt(float(dim))
    if float(0.0) != 0.0 and text_query.shape[1] > 0:
        text_scores = torch.einsum(
            "bthd,bhcd->bhtc", text_query, block_mean
        ) / math.sqrt(float(dim))
        selected_text_count = min(max(int(8), 1), text_scores.shape[2])
        prompt_score = torch.topk(
            text_scores, k=selected_text_count, dim=2
        ).values.mean(dim=2)
        content_score = content_score + float(0.0) * _normalize_scores(
            prompt_score, eps
        )
    if beta != 0.0 and block_count > 1:
        content_score = content_score + float(beta) * _normalize_scores(
            uncertainty, eps
        )
    selected_count = min(max(int(top_k), 1), block_count)
    selected_indices = torch.topk(content_score, k=selected_count, dim=-1).indices
    selected_blocks = torch.zeros(
        batch, heads, block_count, device=key.device, dtype=torch.float32
    )
    selected_blocks.scatter_(2, selected_indices, 1.0)
    token_blocks = block_ids.to(device=key.device, dtype=torch.long)
    token_mask = selected_blocks.gather(
        2, token_blocks.view(1, 1, image_seq_len).expand(batch, heads, image_seq_len)
    )
    return token_mask.permute(0, 2, 1).unsqueeze(-1).to(dtype=key.dtype)


def apply_ba_ucb_router(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    text_seq_len: Optional[int],
    image_positions: Optional[torch.Tensor],
    layer_name: Optional[str],
    enabled: bool = False,
    block_size: int = 16,
    top_k: int = 8,
    strength: float = 0.08,
    value_strength: float = 0.04,
    coarse_block_size: int = 0,
    coarse_top_k: int = 0,
    coarse_strength: float = 0.0,
    coarse_value_strength: float = 0.0,
    beta: float = 0.5,
    current_timestep: Optional[float] = None,
    timestep_start: float = 1.0,
    timestep_full: float = 1.0,
    eps: float = 1e-06,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not enabled or not ba_ucb_layer_is_enabled(layer_name):
        return (query, key, value)
    if text_seq_len is None:
        return (query, key, value)
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "query, key, and value must have shape [batch, seq, heads, dim]."
        )
    if query.shape != key.shape or value.shape[:3] != key.shape[:3]:
        raise ValueError(
            f"query/key/value shape mismatch: {tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
        )
    text_seq_len = int(text_seq_len)
    if text_seq_len < 0 or text_seq_len > key.shape[1]:
        raise ValueError(
            f"text_seq_len={text_seq_len} is outside sequence length {key.shape[1]}"
        )
    gate = _timestep_gate(current_timestep, start=timestep_start, full=timestep_full)
    effective_strength = float(strength) * gate
    effective_value_strength = float(value_strength) * gate
    effective_coarse_strength = float(coarse_strength) * gate
    effective_coarse_value_strength = float(coarse_value_strength) * gate
    fine_active = int(top_k) > 0 and (
        effective_strength != 0.0 or effective_value_strength != 0.0
    )
    coarse_active = (
        int(coarse_block_size) > 0
        and int(coarse_top_k) > 0
        and (effective_coarse_strength != 0.0 or effective_coarse_value_strength != 0.0)
    )
    if not fine_active and (not coarse_active):
        return (query, key, value)
    image_seq_len = key.shape[1] - text_seq_len
    if image_seq_len <= 0:
        return (query, key, value)
    routed_key = key
    routed_value = value
    key_scale_terms = []
    value_scale_terms = []
    prepared_inputs = None
    if fine_active and coarse_active:
        text_query = (
            query[:, :text_seq_len].float()
            if float(0.0) != 0.0
            else query[:, :0].float()
        )
        image_query = query[:, text_seq_len:].float()
        image_key = key[:, text_seq_len:].float()
        prepared_inputs = (
            text_query,
            image_query,
            image_key,
            image_query.mean(dim=1),
            image_key.square(),
        )
    if fine_active:
        (block_ids, block_count) = _cached_ba_ucb_blocks(
            image_positions, image_seq_len, block_size, key.device
        )
        token_mask = _selected_image_token_mask(
            query=query,
            key=key,
            text_seq_len=text_seq_len,
            block_ids=block_ids,
            block_count=block_count,
            top_k=top_k,
            beta=beta,
            eps=eps,
            prepared_inputs=prepared_inputs,
        )
        if effective_strength != 0.0:
            key_scale_terms.append(effective_strength * token_mask)
        if effective_value_strength != 0.0:
            value_scale_terms.append(effective_value_strength * token_mask)
    if coarse_active:
        (coarse_block_ids, coarse_block_count) = _cached_ba_ucb_blocks(
            image_positions, image_seq_len, coarse_block_size, key.device
        )
        coarse_token_mask = _selected_image_token_mask(
            query=query,
            key=key,
            text_seq_len=text_seq_len,
            block_ids=coarse_block_ids,
            block_count=coarse_block_count,
            top_k=coarse_top_k,
            beta=beta,
            eps=eps,
            prepared_inputs=prepared_inputs,
        )
        if effective_coarse_strength != 0.0:
            key_scale_terms.append(effective_coarse_strength * coarse_token_mask)
        if effective_coarse_value_strength != 0.0:
            value_scale_terms.append(
                effective_coarse_value_strength * coarse_token_mask
            )
    if key_scale_terms:
        key_scale = key_scale_terms[0]
        for term in key_scale_terms[1:]:
            key_scale = key_scale + term
        if bool(inplace) and (not torch.is_grad_enabled()):
            routed_key = key
            routed_key[:, text_seq_len:].mul_(1.0 + key_scale)
        else:
            routed_key = key.clone()
            routed_key[:, text_seq_len:] = key[:, text_seq_len:] * (1.0 + key_scale)
    if value_scale_terms:
        value_scale = value_scale_terms[0]
        for term in value_scale_terms[1:]:
            value_scale = value_scale + term
        if bool(inplace) and (not torch.is_grad_enabled()):
            routed_value = value
            routed_value[:, text_seq_len:].mul_(1.0 + value_scale)
        else:
            routed_value = value.clone()
            routed_value[:, text_seq_len:] = value[:, text_seq_len:] * (
                1.0 + value_scale
            )
    return (query, routed_key, routed_value)

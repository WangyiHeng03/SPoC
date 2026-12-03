"""Image-token Q/K pair activity and the runtime context used by SPoC."""

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence
import torch

DEFAULT_AXES_DIMS_ROPE = (16, 56, 56)
_ACTIVE_COLLECTOR = None
_ACTIVE_TIMESTEP = None
_ACTIVE_LAYER = None
_ACTIVE_IMAGE_POSITIONS = None


class QKContributionCollector:
    """Token-weighted pre-RoPE pair-norm products, averaged over all blocks/steps."""

    def __init__(self, axes_dims_rope: Sequence[int] = DEFAULT_AXES_DIMS_ROPE):
        self.axes_dims_rope = tuple(axes_dims_rope)
        if self.axes_dims_rope != DEFAULT_AXES_DIMS_ROPE:
            raise ValueError("This release uses FLUX's (16, 56, 56) RoPE axes.")
        self.reset()

    def reset(self):
        self._weighted_sum = None
        self._weight = 0.0
        self.call_count = 0

    def mean_scores(self):
        return None if self._weighted_sum is None else self._weighted_sum / self._weight

    def sufficient_statistics(self):
        return dict(
            weighted_sum=None
            if self._weighted_sum is None
            else self._weighted_sum.clone(),
            weight=self._weight,
            call_count=self.call_count,
        )

    def record(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        text_seq_len: int,
        current_timestep: Optional[float] = None,
        layer_name: Optional[str] = None,
    ) -> None:
        if query.shape != key.shape:
            raise ValueError(
                f"query/key shape mismatch: {tuple(query.shape)} vs {tuple(key.shape)}"
            )
        if query.ndim != 4:
            raise ValueError(
                f"expected query/key shape [batch, seq, heads, dim], got {tuple(query.shape)}"
            )
        if text_seq_len < 0 or text_seq_len > query.shape[1]:
            raise ValueError(
                f"text_seq_len={text_seq_len} is outside sequence length {query.shape[1]}"
            )
        image_query = query[:, text_seq_len:]
        image_key = key[:, text_seq_len:]
        if image_query.shape[1] == 0:
            return
        required_dim = sum(self.axes_dims_rope)
        if query.shape[-1] < required_dim:
            raise ValueError(
                f"head_dim={query.shape[-1]} is smaller than RoPE dimensions sum={required_dim}"
            )
        with torch.no_grad():
            axis_scores = []
            axis_start = self.axes_dims_rope[0]
            for axis_dim in self.axes_dims_rope[1:]:
                axis_end = axis_start + axis_dim
                q_axis = image_query[..., axis_start:axis_end].float()
                k_axis = image_key[..., axis_start:axis_end].float()
                q_pairs = q_axis.reshape(*q_axis.shape[:-1], axis_dim // 2, 2)
                k_pairs = k_axis.reshape(*k_axis.shape[:-1], axis_dim // 2, 2)
                q_norm = torch.linalg.vector_norm(q_pairs, dim=-1)
                k_norm = torch.linalg.vector_norm(k_pairs, dim=-1)
                axis_scores.append((q_norm * k_norm).mean(dim=(0, 1)).detach().cpu())
                axis_start = axis_end
            scores = torch.stack(axis_scores, dim=0)
            weight = float(image_query.shape[0] * image_query.shape[1])
            self._weighted_sum = (
                scores * weight
                if self._weighted_sum is None
                else self._weighted_sum + scores * weight
            )
            self._weight += weight
            self.call_count += 1


def get_qk_contribution_collector() -> Optional[QKContributionCollector]:
    return _ACTIVE_COLLECTOR


def get_qk_contribution_timestep() -> Optional[float]:
    return _ACTIVE_TIMESTEP


def set_qk_contribution_timestep(current_timestep: Optional[float]) -> None:
    global _ACTIVE_TIMESTEP
    _ACTIVE_TIMESTEP = None if current_timestep is None else float(current_timestep)


def get_qk_contribution_layer() -> Optional[str]:
    return _ACTIVE_LAYER


def set_qk_contribution_layer(layer_name: Optional[str]) -> None:
    global _ACTIVE_LAYER
    _ACTIVE_LAYER = None if layer_name is None else str(layer_name)


def get_qk_contribution_image_positions() -> Optional[torch.Tensor]:
    return _ACTIVE_IMAGE_POSITIONS


def set_qk_contribution_image_positions(
    image_positions: Optional[torch.Tensor],
) -> None:
    global _ACTIVE_IMAGE_POSITIONS
    if image_positions is None:
        _ACTIVE_IMAGE_POSITIONS = None
    else:
        positions = image_positions.detach()
        if positions.ndim != 2 or positions.shape[1] < 2:
            raise ValueError(
                f"image_positions must have shape [tokens, >=2], got {tuple(positions.shape)}"
            )
        _ACTIVE_IMAGE_POSITIONS = positions[:, :2].to(dtype=torch.long).cpu()


def enable_qk_contribution_collector(
    collector: Optional[QKContributionCollector] = None,
) -> QKContributionCollector:
    global _ACTIVE_COLLECTOR
    if collector is None:
        collector = QKContributionCollector()
    _ACTIVE_COLLECTOR = collector
    return collector


def disable_qk_contribution_collector() -> None:
    global _ACTIVE_COLLECTOR
    _ACTIVE_COLLECTOR = None
    set_qk_contribution_timestep(None)
    set_qk_contribution_layer(None)
    set_qk_contribution_image_positions(None)


@contextmanager
def qk_contribution_collection(
    collector: Optional[QKContributionCollector] = None,
) -> Iterator[QKContributionCollector]:
    previous_collector = get_qk_contribution_collector()
    previous_timestep = get_qk_contribution_timestep()
    previous_layer = get_qk_contribution_layer()
    previous_image_positions = get_qk_contribution_image_positions()
    active_collector = enable_qk_contribution_collector(collector)
    try:
        yield active_collector
    finally:
        global _ACTIVE_COLLECTOR
        _ACTIVE_COLLECTOR = previous_collector
        set_qk_contribution_timestep(previous_timestep)
        set_qk_contribution_layer(previous_layer)
        set_qk_contribution_image_positions(previous_image_positions)

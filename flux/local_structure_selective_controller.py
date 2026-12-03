from __future__ import annotations
from flux.constants import PAIR_BANK, GROUP_ORDER, GROUP_TO_PAIRS
import weakref
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple
import torch
import torch.nn.functional as F

GROUP_SCALE_LIMITS: Dict[str, Tuple[float, float]] = {
    "g0": (0.8, 1.25),
    "g1": (0.82, 1.22),
    "g2": (0.82, 1.25),
    "g3": (0.88, 1.15),
}


@dataclass
class LocalSelectiveRoPEOutput:
    region_group_scale_h: torch.Tensor
    region_group_scale_w: torch.Tensor
    token_region_index: torch.Tensor
    token_axis_gain: torch.Tensor
    axis_dims: Tuple[int, int, int]
    qk_power: float
    group_to_pairs: Dict[str, Tuple[int, ...]]
    metrics: Dict[str, float]


class LocalStructureSelectiveRoPEController:
    """Builds local region-wise modulation scales for extended selective-RoPE pairs."""

    def __init__(
        self,
        pair_order: Sequence[int],
        axis_dims: Sequence[int],
        region_grid: int = 12,
        warmup_frac: float = 0.05,
        ramp_end_frac: float = 0.22,
        ema_decay: float = 0.1,
        tail_start_frac: float = 0.4,
        scale_strength: float = 1.55,
        qk_power: float = 0.95,
        occ_quantile: float = 0.75,
    ):
        pair_order = tuple((int(pair) for pair in pair_order))
        axis_dims = tuple((int(dim) for dim in axis_dims))
        if len(axis_dims) != 3:
            raise ValueError(f"Expected three axis dims, got {axis_dims}.")
        if axis_dims[1] % 2 != 0 or axis_dims[2] % 2 != 0:
            raise ValueError(f"Spatial axis dims must be even, got {axis_dims}.")
        if region_grid < 1:
            raise ValueError("region_grid must be >= 1.")
        if pair_order != PAIR_BANK:
            raise ValueError("SPoC uses the fixed paper pair bank.")
        self.pair_order = pair_order
        self.group_to_pairs = GROUP_TO_PAIRS
        self.axis_dims = axis_dims
        self.region_grid = int(region_grid)
        self.warmup_frac = float(warmup_frac)
        self.ramp_end_frac = float(max(ramp_end_frac, warmup_frac + 1e-06))
        self.ema_decay = float(min(max(ema_decay, 0.0), 0.999))
        self.tail_start_frac = float(min(max(tail_start_frac, 0.0), 0.999))
        self.scale_strength = float(max(scale_strength, 0.0))
        self.qk_power = float(min(max(qk_power, 0.0), 1.5))
        self.occ_quantile = float(min(max(occ_quantile, 0.0), 0.99))
        self._ema_h: torch.Tensor | None = None
        self._ema_w: torch.Tensor | None = None
        self._last_metrics: Dict[str, float] | None = None
        self._spatial_kernel_cache: Dict[
            Tuple[str, int | None], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._grid_layout_cache: Dict[
            Tuple[object, ...],
            Tuple[weakref.ReferenceType[torch.Tensor], int, int, bool],
        ] = {}
        self._token_region_index_cache: Dict[
            Tuple[object, ...], Tuple[weakref.ReferenceType[torch.Tensor], torch.Tensor]
        ] = {}
        self._channel_group_index_cache: Dict[Tuple[str, int | None], torch.Tensor] = {}

    @property
    def last_metrics(self) -> Dict[str, float] | None:
        return None if self._last_metrics is None else dict(self._last_metrics)

    def reset(self) -> None:
        self._ema_h = None
        self._ema_w = None
        self._last_metrics = None
        self._grid_layout_cache.clear()
        self._token_region_index_cache.clear()

    def build_local_modulation(
        self,
        hidden_states: torch.Tensor,
        img_positions: torch.Tensor,
        current_timestep: float,
    ) -> LocalSelectiveRoPEOutput:
        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected hidden_states shape [batch, seq, dim], got {tuple(hidden_states.shape)}"
            )
        if img_positions.ndim != 2 or img_positions.shape[-1] != 2:
            raise ValueError(
                f"Expected img_positions shape [seq, 2], got {tuple(img_positions.shape)}"
            )
        if hidden_states.shape[1] != img_positions.shape[0]:
            raise ValueError(
                f"Image token count mismatch between hidden_states and img_positions ({hidden_states.shape[1]} vs {img_positions.shape[0]})."
            )
        activation_map = self._build_activation_map(hidden_states, img_positions)
        (batch_size, height, width) = activation_map.shape
        if height < 2 or width < 2:
            region_group_scale_h = hidden_states.new_ones(
                (batch_size, 1, len(GROUP_ORDER))
            ).float()
            region_group_scale_w = hidden_states.new_ones(
                (batch_size, 1, len(GROUP_ORDER))
            ).float()
            token_region_index = torch.zeros(
                (hidden_states.shape[1],), device=hidden_states.device, dtype=torch.long
            )
            token_axis_gain = hidden_states.new_ones(
                (batch_size, hidden_states.shape[1], 1, sum(self.axis_dims[1:]))
            )
            return LocalSelectiveRoPEOutput(
                region_group_scale_h=region_group_scale_h,
                region_group_scale_w=region_group_scale_w,
                token_region_index=token_region_index,
                token_axis_gain=token_axis_gain,
                axis_dims=self.axis_dims,
                qk_power=self.qk_power,
                group_to_pairs=self.group_to_pairs,
                metrics={},
            )
        region_h = min(self.region_grid, height)
        region_w = min(self.region_grid, width)
        spatial = self._compute_spatial_maps(activation_map)
        region_stats = self._pool_region_stats(
            spatial, region_h=region_h, region_w=region_w
        )
        (region_group_scale_h, region_group_scale_w) = self._build_group_scales(
            region_stats=region_stats, current_timestep=current_timestep
        )
        if self._ema_h is not None and self._ema_h.shape == region_group_scale_h.shape:
            region_group_scale_h = (
                self.ema_decay * self._ema_h
                + (1.0 - self.ema_decay) * region_group_scale_h
            )
            region_group_scale_w = (
                self.ema_decay * self._ema_w
                + (1.0 - self.ema_decay) * region_group_scale_w
            )
        self._ema_h = region_group_scale_h.detach()
        self._ema_w = region_group_scale_w.detach()
        token_region_index = self._build_token_region_index(
            img_positions=img_positions,
            height=height,
            width=width,
            region_h=region_h,
            region_w=region_w,
            device=hidden_states.device,
        )
        token_axis_gain = self._build_token_axis_gain(
            region_group_scale_h=region_group_scale_h,
            region_group_scale_w=region_group_scale_w,
            token_region_index=token_region_index,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        metrics = {
            "aniso_mean": float(region_stats["rho"].mean().item()),
            "detail_mean": float(region_stats["tau"].mean().item()),
            "sharp_mean": float(region_stats["lam"].mean().item()),
            "occ_mean": float(region_stats["occ"].mean().item()),
            "dir_abs_mean": float(region_stats["dir"].abs().mean().item()),
        }
        self._last_metrics = metrics
        return LocalSelectiveRoPEOutput(
            region_group_scale_h=region_group_scale_h,
            region_group_scale_w=region_group_scale_w,
            token_region_index=token_region_index,
            token_axis_gain=token_axis_gain,
            axis_dims=self.axis_dims,
            qk_power=self.qk_power,
            group_to_pairs=self.group_to_pairs,
            metrics=metrics,
        )

    def _controller_gate(self, current_timestep: float) -> float:
        progress = min(max(1.0 - float(current_timestep), 0.0), 1.0)
        if progress <= self.warmup_frac:
            return 0.0
        if progress >= self.ramp_end_frac:
            return 1.0
        return (progress - self.warmup_frac) / max(
            self.ramp_end_frac - self.warmup_frac, 1e-06
        )

    def _tail_gate(self, current_timestep: float) -> float:
        progress = min(max(1.0 - float(current_timestep), 0.0), 1.0)
        if progress <= self.tail_start_frac:
            return 0.0
        return min(
            (progress - self.tail_start_frac) / max(1.0 - self.tail_start_frac, 1e-06),
            1.0,
        )

    def _build_activation_map(
        self, hidden_states: torch.Tensor, img_positions: torch.Tensor
    ) -> torch.Tensor:
        activation = hidden_states.float().abs().mean(dim=-1)
        (positions, height, width, is_regular_grid) = self._resolve_grid_layout(
            img_positions=img_positions, device=hidden_states.device
        )
        if is_regular_grid:
            return activation.reshape(activation.shape[0], height, width)
        maps = torch.zeros(
            (activation.shape[0], height, width),
            dtype=activation.dtype,
            device=hidden_states.device,
        )
        maps[:, positions[:, 0], positions[:, 1]] = activation
        return maps

    def _resolve_grid_layout(
        self, img_positions: torch.Tensor, device: torch.device
    ) -> Tuple[torch.Tensor, int, int, bool]:
        cache_key = self._position_cache_key(img_positions, device)
        cached = self._grid_layout_cache.get(cache_key)
        if cached is not None:
            (cached_positions, height, width, is_regular_grid) = cached
            if cached_positions() is img_positions:
                positions = img_positions.to(device=device, dtype=torch.long)
                return (positions, height, width, is_regular_grid)
            self._grid_layout_cache.pop(cache_key, None)
        positions = img_positions.to(device=device, dtype=torch.long)
        height = int(positions[:, 0].max().item()) + 1
        width = int(positions[:, 1].max().item()) + 1
        is_regular_grid = False
        if int(positions.shape[0]) == height * width:
            flat_index = torch.arange(height * width, device=device, dtype=torch.long)
            is_regular_grid = bool(
                torch.equal(
                    positions[:, 0], torch.div(flat_index, width, rounding_mode="floor")
                )
                and torch.equal(positions[:, 1], torch.remainder(flat_index, width))
            )
        self._drop_dead_position_cache_entries(self._grid_layout_cache)
        self._grid_layout_cache[cache_key] = (
            weakref.ref(img_positions),
            height,
            width,
            is_regular_grid,
        )
        return (positions, height, width, is_regular_grid)

    def _compute_spatial_maps(
        self, activation_map: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        act = activation_map[:, None].float()
        (sobel_x, sobel_y, laplace) = self._get_spatial_kernels(act.device)
        gx = F.conv2d(act, sobel_x, padding=1)
        gy = F.conv2d(act, sobel_y, padding=1)
        lap = F.conv2d(act, laplace, padding=1)
        grad_mag = torch.sqrt(gx.square() + gy.square() + 1e-08)
        flat_grad = grad_mag.flatten(1)
        occ_threshold = torch.quantile(flat_grad, self.occ_quantile, dim=1)
        return {
            "act": act,
            "gx": gx,
            "gy": gy,
            "lap": lap,
            "grad_mag": grad_mag,
            "occ_threshold": occ_threshold,
        }

    def _get_spatial_kernels(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device.type, device.index)
        cached = self._spatial_kernel_cache.get(key)
        if cached is None:
            cached = self._build_spatial_kernels(device)
            self._spatial_kernel_cache[key] = cached
        return cached

    @staticmethod
    def _build_spatial_kernels(
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sobel_x = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0)
        sobel_y = torch.tensor(
            [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0)
        laplace = torch.tensor(
            [[[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0)
        return (sobel_x, sobel_y, laplace)

    def _pool_region_stats(
        self, spatial: Dict[str, torch.Tensor], region_h: int, region_w: int
    ) -> Dict[str, torch.Tensor]:
        pooled_shape = (region_h, region_w)
        eps = 1e-06
        act_mean = F.adaptive_avg_pool2d(spatial["act"].abs(), pooled_shape) + eps
        j_xx = F.adaptive_avg_pool2d(spatial["gx"].square(), pooled_shape)
        j_yy = F.adaptive_avg_pool2d(spatial["gy"].square(), pooled_shape)
        j_xy = F.adaptive_avg_pool2d(spatial["gx"] * spatial["gy"], pooled_shape)
        rho = torch.sqrt((j_xx - j_yy).square() + 4.0 * j_xy.square()) / (
            j_xx + j_yy + eps
        )
        theta = 0.5 * torch.atan2(2.0 * j_xy, j_xx - j_yy + eps)
        tau = F.adaptive_avg_pool2d(spatial["grad_mag"], pooled_shape) / act_mean
        lam = F.adaptive_avg_pool2d(spatial["lap"].abs(), pooled_shape) / act_mean
        threshold = spatial["occ_threshold"][:, None, None, None]
        occ_mask = (spatial["grad_mag"] > threshold).float()
        occ = F.adaptive_avg_pool2d(occ_mask, pooled_shape)
        rho = rho.squeeze(1).flatten(1)
        theta = theta.squeeze(1).flatten(1)
        tau = tau.squeeze(1).flatten(1)
        lam = lam.squeeze(1).flatten(1)
        occ = occ.squeeze(1).flatten(1)
        dir_proj = torch.clamp(rho, 0.0, 1.5) / 1.5 * torch.cos(2.0 * theta)
        return {
            "rho": rho,
            "theta": theta,
            "tau": tau,
            "lam": lam,
            "occ": occ,
            "dir": torch.clamp(dir_proj, -1.0, 1.0),
        }

    def _build_group_scales(
        self, region_stats: Dict[str, torch.Tensor], current_timestep: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = self._controller_gate(current_timestep)
        tail_gate = self._tail_gate(current_timestep)
        rho = torch.clamp(region_stats["rho"], 0.0, 1.5) / 1.5
        detail = torch.sigmoid(1.75 * self._zscore(region_stats["tau"]))
        sharp = torch.sigmoid(1.75 * self._zscore(region_stats["lam"]))
        occ_norm = torch.sigmoid(1.5 * self._zscore(region_stats["occ"]))
        struct = torch.clamp(0.5 * region_stats["occ"] + 0.5 * occ_norm, 0.0, 1.0)
        dir_proj = region_stats["dir"]
        base = torch.ones_like(rho)
        g0 = base + struct * (0.22 * rho - 0.14 * detail)
        g1 = base + struct * (0.1 * rho + 0.08 * detail)
        g2 = base + struct * (0.2 * detail - 0.06 * rho)
        g3 = base + tail_gate * struct * (0.12 * sharp + 0.06 * detail)
        stacked = torch.stack([g0, g1, g2, g3], dim=-1)
        stacked = 1.0 + gate * self.scale_strength * (stacked - 1.0)
        alpha = stacked.new_tensor([0.18, 0.14, 0.12, 0.08]).view(1, 1, -1)
        dir_term = dir_proj.unsqueeze(-1)
        region_group_scale_w = stacked * (1.0 + alpha * dir_term)
        region_group_scale_h = stacked * (1.0 - alpha * dir_term)
        region_group_scale_h = self._clamp_group_scales(region_group_scale_h)
        region_group_scale_w = self._clamp_group_scales(region_group_scale_w)
        return (region_group_scale_h, region_group_scale_w)

    def _build_token_region_index(
        self,
        img_positions: torch.Tensor,
        height: int,
        width: int,
        region_h: int,
        region_w: int,
        device: torch.device,
    ) -> torch.Tensor:
        cache_key = self._position_cache_key(
            img_positions, device, int(height), int(width), int(region_h), int(region_w)
        )
        cached = self._token_region_index_cache.get(cache_key)
        if cached is not None:
            (cached_positions, cached_index) = cached
            if cached_positions() is img_positions:
                return cached_index
            self._token_region_index_cache.pop(cache_key, None)
        positions = img_positions.to(device=device, dtype=torch.long)
        row = torch.clamp(
            positions[:, 0] * region_h // max(height, 1), min=0, max=region_h - 1
        )
        col = torch.clamp(
            positions[:, 1] * region_w // max(width, 1), min=0, max=region_w - 1
        )
        token_region_index = row * region_w + col
        self._drop_dead_position_cache_entries(self._token_region_index_cache)
        self._token_region_index_cache[cache_key] = (
            weakref.ref(img_positions),
            token_region_index,
        )
        return token_region_index

    @staticmethod
    def _drop_dead_position_cache_entries(
        cache: Dict[Tuple[object, ...], tuple],
    ) -> None:
        dead_keys = [key for (key, value) in cache.items() if value[0]() is None]
        for key in dead_keys:
            cache.pop(key, None)

    @staticmethod
    def _position_cache_key(
        img_positions: torch.Tensor, device: torch.device, *extra: int
    ) -> Tuple[object, ...]:
        return (
            id(img_positions),
            tuple((int(dim) for dim in img_positions.shape)),
            tuple((int(stride) for stride in img_positions.stride())),
            LocalStructureSelectiveRoPEController._tensor_version(img_positions),
            img_positions.device.type,
            img_positions.device.index,
            img_positions.dtype,
            device.type,
            device.index,
            *extra,
        )

    @staticmethod
    def _tensor_version(tensor: torch.Tensor) -> int | None:
        try:
            return int(tensor._version)
        except RuntimeError:
            return None

    def _build_token_axis_gain(
        self,
        region_group_scale_h: torch.Tensor,
        region_group_scale_w: torch.Tensor,
        token_region_index: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        per_token_h = region_group_scale_h[:, token_region_index, :]
        per_token_w = region_group_scale_w[:, token_region_index, :]
        neutral = torch.ones_like(per_token_h[..., :1])
        group_gain = torch.pow(
            torch.clamp(
                torch.cat((neutral, per_token_h, per_token_w), dim=-1), min=0.0001
            ),
            self.qk_power,
        ).to(dtype=dtype)
        channel_group_index = self._get_channel_group_index(device)
        return group_gain[..., channel_group_index].unsqueeze(2)

    def _get_channel_group_index(self, device: torch.device) -> torch.Tensor:
        cache_key = (device.type, device.index)
        cached = self._channel_group_index_cache.get(cache_key)
        if cached is not None:
            return cached
        (_, height_axis_dim, width_axis_dim) = self.axis_dims
        total_dim = height_axis_dim + width_axis_dim
        channel_group_index = torch.zeros(total_dim, device=device, dtype=torch.long)
        axis_specs = (
            (0, height_axis_dim, 1),
            (height_axis_dim, width_axis_dim, 1 + len(GROUP_ORDER)),
        )
        for axis_start, axis_dim, group_offset in axis_specs:
            pair_count = axis_dim // 2
            for group_index, group_name in enumerate(GROUP_ORDER):
                for pair_index in self.group_to_pairs[group_name]:
                    if pair_index >= pair_count:
                        continue
                    channel_start = axis_start + 2 * pair_index
                    channel_group_index[channel_start : channel_start + 2] = (
                        group_offset + group_index
                    )
        self._channel_group_index_cache[cache_key] = channel_group_index
        return channel_group_index

    def _clamp_group_scales(self, scales: torch.Tensor) -> torch.Tensor:
        clamped = scales.clone()
        for index, group_name in enumerate(GROUP_ORDER):
            (low, high) = GROUP_SCALE_LIMITS[group_name]
            clamped[..., index] = clamped[..., index].clamp(low, high)
        return clamped

    @staticmethod
    def _zscore(values: torch.Tensor) -> torch.Tensor:
        mean = values.mean(dim=1, keepdim=True)
        std = values.std(dim=1, keepdim=True, unbiased=False)
        return (values - mean) / (std + 1e-06)

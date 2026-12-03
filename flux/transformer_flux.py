# Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
from typing import Any, Dict, List, Optional, Tuple, Union
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flux.qk_contribution import (
    get_qk_contribution_collector,
    get_qk_contribution_image_positions,
    get_qk_contribution_layer,
    get_qk_contribution_timestep,
    set_qk_contribution_layer,
    set_qk_contribution_image_positions,
    set_qk_contribution_timestep,
)
from flux.ba_ucb_router import apply_ba_ucb_router
from flux.constants import PAIR_BANK
from flux.local_structure_selective_controller import (
    GROUP_ORDER as LOCAL_GROUP_ORDER,
    GROUP_TO_PAIRS as LOCAL_GROUP_TO_PAIRS,
    LocalStructureSelectiveRoPEController,
)
from flux.rope_calibration import apply_selective_rope_intervention
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import (
    FluxTransformer2DLoadersMixin,
    FromOriginalModelMixin,
    PeftAdapterMixin,
)
from diffusers.utils import (
    USE_PEFT_BACKEND,
    logging,
    scale_lora_layers,
    unscale_lora_layers,
)
from diffusers.utils.torch_utils import maybe_allow_in_graph
from diffusers.models.attention import AttentionMixin, AttentionModuleMixin, FeedForward
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.embeddings import (
    CombinedTimestepGuidanceTextProjEmbeddings,
    CombinedTimestepTextProjEmbeddings,
    apply_rotary_emb,
)
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import (
    AdaLayerNormContinuous,
    AdaLayerNormZero,
    AdaLayerNormZeroSingle,
)

logger = logging.get_logger(__name__)
SHARP_ALPHA_S = 3.0


def compute_rs_kappa_rds(
    current_timestep: float, alpha: float = SHARP_ALPHA_S
) -> float:
    """
    Rational Decay Scheduler (RDS) - 有理衰减调度器
    专为遥感极高频细节设计的平滑快速衰减函数

    Args:
        current_timestep: 当前归一化时间步 [0, 1]
        alpha: 衰减控制因子 (alpha >= 1)，论文默认 αs=3
    """
    alpha = max(1.0, alpha)
    return current_timestep / (alpha - (alpha - 1.0) * current_timestep)


def _scalar_timestep_value(timestep: torch.Tensor | float | int) -> float:
    if isinstance(timestep, torch.Tensor):
        flat = timestep.detach().flatten()
        if flat.numel() == 0:
            raise ValueError("timestep tensor must not be empty")
        first = flat[0]
        if flat.numel() > 1 and (not torch.allclose(flat, first.expand_as(flat))):
            raise ValueError(
                "batched transformer calls must use the same timestep for every sample"
            )
        return float(first.item())
    return float(timestep)


def _get_projections(attn: "FluxAttention", hidden_states, encoder_hidden_states=None):
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)
    encoder_query = encoder_key = encoder_value = None
    if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
        encoder_query = attn.add_q_proj(encoder_hidden_states)
        encoder_key = attn.add_k_proj(encoder_hidden_states)
        encoder_value = attn.add_v_proj(encoder_hidden_states)
    return (query, key, value, encoder_query, encoder_key, encoder_value)


def _get_fused_projections(
    attn: "FluxAttention", hidden_states, encoder_hidden_states=None
):
    (query, key, value) = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    encoder_query = encoder_key = encoder_value = (None,)
    if encoder_hidden_states is not None and hasattr(attn, "to_added_qkv"):
        (encoder_query, encoder_key, encoder_value) = attn.to_added_qkv(
            encoder_hidden_states
        ).chunk(3, dim=-1)
    return (query, key, value, encoder_query, encoder_key, encoder_value)


def _get_qkv_projections(
    attn: "FluxAttention", hidden_states, encoder_hidden_states=None
):
    if attn.fused_projections:
        return _get_fused_projections(attn, hidden_states, encoder_hidden_states)
    return _get_projections(attn, hidden_states, encoder_hidden_states)


def _apply_local_group_scales_to_axis(
    image_tensor: torch.Tensor,
    region_group_scales: torch.Tensor,
    token_region_index: torch.Tensor,
    axis_start: int,
    axis_dim: int,
    qk_power: float,
    group_to_pairs=None,
):
    if axis_dim <= 0:
        return
    (batch_size, seq_img, num_heads, _) = image_tensor.shape
    pair_count = axis_dim // 2
    if pair_count <= 0:
        return
    axis_view = image_tensor[..., axis_start : axis_start + axis_dim]
    axis_pairs = axis_view.reshape(batch_size, seq_img, num_heads, pair_count, 2)
    per_token_group = region_group_scales[:, token_region_index, :]
    group_to_pairs = group_to_pairs or LOCAL_GROUP_TO_PAIRS
    for group_index, group_name in enumerate(LOCAL_GROUP_ORDER):
        pair_indices = group_to_pairs[group_name]
        if not pair_indices:
            continue
        gain = torch.pow(
            torch.clamp(per_token_group[..., group_index], min=0.0001), float(qk_power)
        ).to(axis_pairs.dtype)
        gain = gain.unsqueeze(2).unsqueeze(3).unsqueeze(-1)
        axis_pairs[..., pair_indices, :] = axis_pairs[..., pair_indices, :] * gain
    image_tensor[..., axis_start : axis_start + axis_dim] = axis_pairs.reshape(
        batch_size, seq_img, num_heads, axis_dim
    )


def apply_local_selective_rope_modulation(
    attn: "FluxAttention",
    tensor: torch.Tensor,
    text_seq_len: Optional[int],
    inplace: bool = False,
) -> torch.Tensor:
    runtime = getattr(attn, "local_selective_runtime", None)
    if runtime is None or text_seq_len is None:
        return tensor
    seq_img = tensor.shape[1] - int(text_seq_len)
    if seq_img <= 0:
        return tensor
    if runtime.token_region_index.shape[0] != seq_img:
        return tensor
    token_region_index = runtime.token_region_index.to(
        device=tensor.device, dtype=torch.long
    )
    region_group_scale_h = runtime.region_group_scale_h.to(
        device=tensor.device, dtype=torch.float32
    )
    region_group_scale_w = runtime.region_group_scale_w.to(
        device=tensor.device, dtype=torch.float32
    )
    group_to_pairs = getattr(runtime, "group_to_pairs", LOCAL_GROUP_TO_PAIRS)
    (text_axis_dim, height_axis_dim, width_axis_dim) = runtime.axis_dims
    use_optimized_inplace = bool(inplace) and (not torch.is_grad_enabled())
    output = tensor if use_optimized_inplace else tensor.clone()
    token_axis_gain = getattr(runtime, "token_axis_gain", None)
    if (
        token_axis_gain is not None
        and token_axis_gain.numel() > 0
        and (token_axis_gain.shape[1] == seq_img)
        and (token_axis_gain.shape[-1] == height_axis_dim + width_axis_dim)
        and (tensor.dtype == torch.bfloat16)
    ):
        output[
            :,
            text_seq_len:,
            :,
            text_axis_dim : text_axis_dim + height_axis_dim + width_axis_dim,
        ].mul_(token_axis_gain.to(device=tensor.device, dtype=tensor.dtype))
        return output
    image_tensor = output[:, text_seq_len:, :, :]
    _apply_local_group_scales_to_axis(
        image_tensor=image_tensor,
        region_group_scales=region_group_scale_h,
        token_region_index=token_region_index,
        axis_start=text_axis_dim,
        axis_dim=height_axis_dim,
        qk_power=runtime.qk_power,
        group_to_pairs=group_to_pairs,
    )
    _apply_local_group_scales_to_axis(
        image_tensor=image_tensor,
        region_group_scales=region_group_scale_w,
        token_region_index=token_region_index,
        axis_start=text_axis_dim + height_axis_dim,
        axis_dim=width_axis_dim,
        qk_power=runtime.qk_power,
        group_to_pairs=group_to_pairs,
    )
    output[:, text_seq_len:, :, :] = image_tensor
    return output


class FluxAttnProcessor:
    _attention_backend = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                f"{self.__class__.__name__} requires PyTorch 2.0. Please upgrade your pytorch version."
            )

    def __call__(
        self,
        attn: "FluxAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        qk_text_seq_len: Optional[int] = None,
        ba_ucb_router: bool = False,
        ba_ucb_block_size: int = 16,
        ba_ucb_top_k: int = 8,
        ba_ucb_strength: float = 0.08,
        ba_ucb_value_strength: float = 0.04,
        ba_ucb_coarse_block_size: int = 0,
        ba_ucb_coarse_top_k: int = 0,
        ba_ucb_coarse_strength: float = 0.0,
        ba_ucb_coarse_value_strength: float = 0.0,
        ba_ucb_beta: float = 0.5,
        ba_ucb_timestep_start: float = 1.0,
        ba_ucb_timestep_full: float = 1.0,
    ) -> torch.Tensor:
        (query, key, value, encoder_query, encoder_key, encoder_value) = (
            _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        )
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
            qk_text_seq_len = encoder_hidden_states.shape[1]
        (query, key, value) = apply_ba_ucb_router(
            query=query,
            key=key,
            value=value,
            text_seq_len=qk_text_seq_len,
            image_positions=get_qk_contribution_image_positions(),
            layer_name=get_qk_contribution_layer(),
            enabled=ba_ucb_router,
            block_size=ba_ucb_block_size,
            top_k=ba_ucb_top_k,
            strength=ba_ucb_strength,
            value_strength=ba_ucb_value_strength,
            coarse_block_size=ba_ucb_coarse_block_size,
            coarse_top_k=ba_ucb_coarse_top_k,
            coarse_strength=ba_ucb_coarse_strength,
            coarse_value_strength=ba_ucb_coarse_value_strength,
            beta=ba_ucb_beta,
            current_timestep=get_qk_contribution_timestep(),
            timestep_start=ba_ucb_timestep_start,
            timestep_full=ba_ucb_timestep_full,
            inplace=True,
        )
        collector = get_qk_contribution_collector()
        if collector is not None and qk_text_seq_len is not None:
            collector.record(
                query,
                key,
                text_seq_len=qk_text_seq_len,
                current_timestep=get_qk_contribution_timestep(),
                layer_name=get_qk_contribution_layer(),
            )
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
            query = apply_local_selective_rope_modulation(
                attn, query, qk_text_seq_len, inplace=True
            )
            key = apply_local_selective_rope_modulation(
                attn, key, qk_text_seq_len, inplace=True
            )
        hidden_states = dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, backend=self._attention_backend
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        if encoder_hidden_states is not None:
            (encoder_hidden_states, hidden_states) = hidden_states.split_with_sizes(
                [
                    encoder_hidden_states.shape[1],
                    hidden_states.shape[1] - encoder_hidden_states.shape[1],
                ],
                dim=1,
            )
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            return (hidden_states, encoder_hidden_states)
        else:
            return hidden_states


class FluxIPAdapterAttnProcessor(torch.nn.Module):
    """Flux Attention processor for IP-Adapter."""

    _attention_backend = None

    def __init__(
        self,
        hidden_size: int,
        cross_attention_dim: int,
        num_tokens=(4,),
        scale=1.0,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                f"{self.__class__.__name__} requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0."
            )
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        if not isinstance(num_tokens, (tuple, list)):
            num_tokens = [num_tokens]
        if not isinstance(scale, list):
            scale = [scale] * len(num_tokens)
        if len(scale) != len(num_tokens):
            raise ValueError(
                "`scale` should be a list of integers with the same length as `num_tokens`."
            )
        self.scale = scale
        self.to_k_ip = nn.ModuleList(
            [
                nn.Linear(
                    cross_attention_dim,
                    hidden_size,
                    bias=True,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(len(num_tokens))
            ]
        )
        self.to_v_ip = nn.ModuleList(
            [
                nn.Linear(
                    cross_attention_dim,
                    hidden_size,
                    bias=True,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(len(num_tokens))
            ]
        )

    def __call__(
        self,
        attn: "FluxAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        ip_hidden_states: Optional[List[torch.Tensor]] = None,
        ip_adapter_masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]
        (query, key, value, encoder_query, encoder_key, encoder_value) = (
            _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        )
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        ip_query = query
        if encoder_hidden_states is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
            query = apply_local_selective_rope_modulation(
                attn,
                query,
                encoder_hidden_states.shape[1]
                if encoder_hidden_states is not None
                else None,
                inplace=True,
            )
            key = apply_local_selective_rope_modulation(
                attn,
                key,
                encoder_hidden_states.shape[1]
                if encoder_hidden_states is not None
                else None,
                inplace=True,
            )
        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        if encoder_hidden_states is not None:
            (encoder_hidden_states, hidden_states) = hidden_states.split_with_sizes(
                [
                    encoder_hidden_states.shape[1],
                    hidden_states.shape[1] - encoder_hidden_states.shape[1],
                ],
                dim=1,
            )
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
            ip_attn_output = torch.zeros_like(hidden_states)
            for current_ip_hidden_states, scale, to_k_ip, to_v_ip in zip(
                ip_hidden_states, self.scale, self.to_k_ip, self.to_v_ip
            ):
                ip_key = to_k_ip(current_ip_hidden_states)
                ip_value = to_v_ip(current_ip_hidden_states)
                ip_key = ip_key.view(batch_size, -1, attn.heads, attn.head_dim)
                ip_value = ip_value.view(batch_size, -1, attn.heads, attn.head_dim)
                current_ip_hidden_states = dispatch_attention_fn(
                    ip_query,
                    ip_key,
                    ip_value,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                    backend=self._attention_backend,
                )
                current_ip_hidden_states = current_ip_hidden_states.reshape(
                    batch_size, -1, attn.heads * attn.head_dim
                )
                current_ip_hidden_states = current_ip_hidden_states.to(ip_query.dtype)
                ip_attn_output += scale * current_ip_hidden_states
            return (hidden_states, encoder_hidden_states, ip_attn_output)
        else:
            return hidden_states


class FluxAttention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = FluxAttnProcessor
    _available_processors = [FluxAttnProcessor, FluxIPAdapterAttnProcessor]

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
        added_kv_proj_dim: Optional[int] = None,
        added_proj_bias: Optional[bool] = True,
        out_bias: bool = True,
        eps: float = 1e-05,
        out_dim: int = None,
        context_pre_only: Optional[bool] = None,
        pre_only: bool = False,
        elementwise_affine: bool = True,
        processor=None,
    ):
        super().__init__()
        self.head_dim = dim_head
        self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        self.query_dim = query_dim
        self.use_bias = bias
        self.dropout = dropout
        self.out_dim = out_dim if out_dim is not None else query_dim
        self.context_pre_only = context_pre_only
        self.pre_only = pre_only
        self.heads = out_dim // dim_head if out_dim is not None else heads
        self.added_kv_proj_dim = added_kv_proj_dim
        self.added_proj_bias = added_proj_bias
        self.norm_q = torch.nn.RMSNorm(
            dim_head, eps=eps, elementwise_affine=elementwise_affine
        )
        self.norm_k = torch.nn.RMSNorm(
            dim_head, eps=eps, elementwise_affine=elementwise_affine
        )
        self.to_q = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_k = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        self.to_v = torch.nn.Linear(query_dim, self.inner_dim, bias=bias)
        if not self.pre_only:
            self.to_out = torch.nn.ModuleList([])
            self.to_out.append(
                torch.nn.Linear(self.inner_dim, self.out_dim, bias=out_bias)
            )
            self.to_out.append(torch.nn.Dropout(dropout))
        if added_kv_proj_dim is not None:
            self.norm_added_q = torch.nn.RMSNorm(dim_head, eps=eps)
            self.norm_added_k = torch.nn.RMSNorm(dim_head, eps=eps)
            self.add_q_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.add_k_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.add_v_proj = torch.nn.Linear(
                added_kv_proj_dim, self.inner_dim, bias=added_proj_bias
            )
            self.to_add_out = torch.nn.Linear(self.inner_dim, query_dim, bias=out_bias)
        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_parameters = set(
            inspect.signature(self.processor.__call__).parameters.keys()
        )
        quiet_attn_parameters = {"ip_adapter_masks", "ip_hidden_states"}
        unused_kwargs = [
            k
            for (k, _) in kwargs.items()
            if k not in attn_parameters and k not in quiet_attn_parameters
        ]
        if len(unused_kwargs) > 0:
            logger.warning(
                f"joint_attention_kwargs {unused_kwargs} are not expected by {self.processor.__class__.__name__} and will be ignored."
            )
        kwargs = {k: w for (k, w) in kwargs.items() if k in attn_parameters}
        return self.processor(
            self,
            hidden_states,
            encoder_hidden_states,
            attention_mask,
            image_rotary_emb,
            **kwargs,
        )


@maybe_allow_in_graph
class FluxSingleTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.mlp_hidden_dim = int(dim * mlp_ratio)
        self.norm = AdaLayerNormZeroSingle(dim)
        self.proj_mlp = nn.Linear(dim, self.mlp_hidden_dim)
        self.act_mlp = nn.GELU(approximate="tanh")
        self.proj_out = nn.Linear(dim + self.mlp_hidden_dim, dim)
        self.attn = FluxAttention(
            query_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            bias=True,
            processor=FluxAttnProcessor(),
            eps=1e-06,
            pre_only=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_seq_len = encoder_hidden_states.shape[1]
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        residual = hidden_states
        (norm_hidden_states, gate) = self.norm(hidden_states, emb=temb)
        mlp_hidden_states = self.act_mlp(self.proj_mlp(norm_hidden_states))
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states=norm_hidden_states,
            image_rotary_emb=image_rotary_emb,
            qk_text_seq_len=text_seq_len,
            **joint_attention_kwargs,
        )
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=2)
        gate = gate.unsqueeze(1)
        hidden_states = gate * self.proj_out(hidden_states)
        hidden_states = residual + hidden_states
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        (encoder_hidden_states, hidden_states) = (
            hidden_states[:, :text_seq_len],
            hidden_states[:, text_seq_len:],
        )
        return (encoder_hidden_states, hidden_states)


@maybe_allow_in_graph
class FluxTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        qk_norm: str = "rms_norm",
        eps: float = 1e-06,
    ):
        super().__init__()
        self.norm1 = AdaLayerNormZero(dim)
        self.norm1_context = AdaLayerNormZero(dim)
        self.attn = FluxAttention(
            query_dim=dim,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=False,
            bias=True,
            processor=FluxAttnProcessor(),
            eps=eps,
        )
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-06)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")
        self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-06)
        self.ff_context = FeedForward(
            dim=dim, dim_out=dim, activation_fn="gelu-approximate"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        (norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp) = self.norm1(
            hidden_states, emb=temb
        )
        (
            norm_encoder_hidden_states,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        ) = self.norm1_context(encoder_hidden_states, emb=temb)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attention_outputs = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            **joint_attention_kwargs,
        )
        if len(attention_outputs) == 2:
            (attn_output, context_attn_output) = attention_outputs
        elif len(attention_outputs) == 3:
            (attn_output, context_attn_output, ip_attn_output) = attention_outputs
        attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = hidden_states + attn_output
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = (
            norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        )
        ff_output = self.ff(norm_hidden_states)
        ff_output = gate_mlp.unsqueeze(1) * ff_output
        hidden_states = hidden_states + ff_output
        if len(attention_outputs) == 3:
            hidden_states = hidden_states + ip_attn_output
        context_attn_output = c_gate_msa.unsqueeze(1) * context_attn_output
        encoder_hidden_states = encoder_hidden_states + context_attn_output
        norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
        norm_encoder_hidden_states = (
            norm_encoder_hidden_states * (1 + c_scale_mlp[:, None])
            + c_shift_mlp[:, None]
        )
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = (
            encoder_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output
        )
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        return (encoder_hidden_states, hidden_states)


def find_correction_factor(num_rotations, dim, base, max_position_embeddings):
    return (
        dim
        * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))
        / (2 * math.log(base))
    )


def find_correction_range(low_ratio, high_ratio, dim, base, ori_max_pe_len):
    """
    Find the correction range for NTK-by-parts interpolation.
    """
    low = np.floor(find_correction_factor(low_ratio, dim, base, ori_max_pe_len))
    high = np.ceil(find_correction_factor(high_ratio, dim, base, ori_max_pe_len))
    return (max(low, 0), min(high, dim - 1))


def linear_ramp_mask(min, max, dim):
    if min == max:
        max += 0.001
    linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
    ramp_func = torch.clamp(linear_func, 0, 1)
    return ramp_func


def find_newbase_ntk(dim, base, scale):
    """
    Calculate the new base for NTK-aware scaling.
    """
    return base * scale ** (dim / (dim - 2))


def get_1d_rotary_pos_embed(
    dim: int,
    pos: Union[np.ndarray, int],
    theta: float = 10000.0,
    freqs_dtype=torch.float32,
    yarn=False,
    max_pe_len=None,
    ori_max_pe_len=64,
    current_timestep=1.0,
    selective_rope_strength: float = 0.0,
    selective_rope_resolution_gate_start_scale: float = 1.0,
    selective_rope_resolution_gate_full_scale: float = 2.0,
    selective_rope_axis: str = "image",
    resolution_scale=1.0,
):
    """SHARP spatial schedule with selective Frequency Blend on the fixed bank."""
    assert dim % 2 == 0
    if isinstance(pos, int):
        pos = torch.arange(pos)
    if isinstance(pos, np.ndarray):
        pos = torch.from_numpy(pos)
    device = pos.device
    apply_yarn_mscale = False
    freqs_base = 1.0 / theta ** (
        torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim
    )
    if yarn and max_pe_len is not None and (max_pe_len > ori_max_pe_len):
        if not isinstance(max_pe_len, torch.Tensor):
            max_pe_len = torch.tensor(max_pe_len, dtype=freqs_dtype, device=device)
        scale = torch.clamp_min(max_pe_len / ori_max_pe_len, 1.0)
        apply_yarn_mscale = True
        beta_0 = 1.25
        beta_1 = 0.75
        gamma_0 = 16
        gamma_1 = 2
        freqs_linear = 1.0 / torch.einsum(
            "..., f -> ... f",
            scale,
            theta ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim),
        )
        kappa = compute_rs_kappa_rds(current_timestep, alpha=SHARP_ALPHA_S)
        beta_0 = beta_0 * kappa
        beta_1 = beta_1 * kappa
        new_base = find_newbase_ntk(dim, theta, scale)
        if new_base.dim() > 0:
            new_base = new_base.view(-1, 1)
        freqs_ntk = 1.0 / torch.pow(
            new_base, torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim
        )
        if freqs_ntk.dim() > 1:
            freqs_ntk = freqs_ntk.squeeze()
        (low, high) = find_correction_range(beta_0, beta_1, dim, theta, ori_max_pe_len)
        low = max(0, low)
        high = min(dim // 2, high)
        freqs_mask = 1 - linear_ramp_mask(low, high, dim // 2).to(device).to(
            freqs_dtype
        )
        freqs = freqs_linear * (1 - freqs_mask) + freqs_ntk * freqs_mask
        gamma_0 = gamma_0 * kappa
        gamma_1 = gamma_1 * kappa
        (low, high) = find_correction_range(
            gamma_0, gamma_1, dim, theta, ori_max_pe_len
        )
        low = max(0, low)
        high = min(dim // 2, high)
        freqs_mask = 1 - linear_ramp_mask(low, high, dim // 2).to(device).to(
            freqs_dtype
        )
        freqs = freqs * (1 - freqs_mask) + freqs_base * freqs_mask
    else:
        theta_ntk = theta * 1.0
        freqs = (
            1.0
            / theta_ntk
            ** (torch.arange(0, dim, 2, dtype=freqs_dtype, device=device) / dim)
            / 1.0
        )
    if selective_rope_axis in {"height", "width"}:
        freqs = apply_selective_rope_intervention(
            freqs=freqs,
            freqs_base=freqs_base,
            selected_pairs=PAIR_BANK,
            strength=selective_rope_strength,
            spatial_scale=resolution_scale,
            resolution_gate_start_scale=selective_rope_resolution_gate_start_scale,
            resolution_gate_full_scale=selective_rope_resolution_gate_full_scale,
        )
    freqs = torch.outer(pos, freqs)
    is_npu = freqs.device.type == "npu"
    if is_npu:
        freqs = freqs.float()
    freqs_cos = (
        freqs.cos().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
    )
    freqs_sin = (
        freqs.sin().repeat_interleave(2, dim=1, output_size=freqs.shape[1] * 2).float()
    )
    if apply_yarn_mscale:
        mscale = torch.where(
            scale <= 1.0, torch.tensor(1.0), 0.1 * torch.log(scale) + 1.0
        ).to(scale)
        freqs_cos = freqs_cos * mscale
        freqs_sin = freqs_sin * mscale
    return (freqs_cos, freqs_sin)


class FluxPosEmbed(nn.Module):
    """Final SPoC: SHARP schedule, fixed pair-bank blend, regional axis gain."""

    def __init__(
        self,
        theta,
        axes_dim,
        selective_rope_strength=0.45,
        selective_rope_resolution_gate_start_scale=1.0,
        selective_rope_resolution_gate_full_scale=2.0,
        selective_rope_geometry_region_grid=12,
        selective_rope_geometry_warmup_frac=0.05,
        selective_rope_geometry_ramp_end_frac=0.22,
        selective_rope_geometry_ema_decay=0.1,
        selective_rope_geometry_tail_start_frac=0.4,
        selective_rope_geometry_local_scale_strength=1.55,
        selective_rope_geometry_local_qk_power=0.95,
    ):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim
        self.base_resolution = 1024
        self.patch_size = 16
        self.base_patches = self.base_resolution // self.patch_size
        self.current_timestep = 1.0
        self.selective_rope_strength = selective_rope_strength
        self.selective_rope_resolution_gate_start_scale = (
            selective_rope_resolution_gate_start_scale
        )
        self.selective_rope_resolution_gate_full_scale = (
            selective_rope_resolution_gate_full_scale
        )
        self._local_structure_controller = LocalStructureSelectiveRoPEController(
            pair_order=PAIR_BANK,
            axis_dims=axes_dim,
            region_grid=selective_rope_geometry_region_grid,
            warmup_frac=selective_rope_geometry_warmup_frac,
            ramp_end_frac=selective_rope_geometry_ramp_end_frac,
            ema_decay=selective_rope_geometry_ema_decay,
            tail_start_frac=selective_rope_geometry_tail_start_frac,
            scale_strength=selective_rope_geometry_local_scale_strength,
            qk_power=selective_rope_geometry_local_qk_power,
        )

    def set_timestep(self, timestep):
        self.current_timestep = timestep

    def reset_geometry_controller_state(self):
        self._local_structure_controller.reset()

    def build_local_selective_runtime(self, hidden_states, img_positions):
        return self._local_structure_controller.build_local_modulation(
            hidden_states=hidden_states,
            img_positions=img_positions,
            current_timestep=self.current_timestep,
        )

    def forward(self, ids):
        n_axes = ids.shape[-1]
        pos = ids.float()
        freqs_dtype = (
            torch.float32 if ids.device.type in ("mps", "npu") else torch.float64
        )
        height_patches = max(int(pos[:, 1].max().item()) + 1, 1)
        width_patches = max(int(pos[:, 2].max().item()) + 1, 1)
        resolution_scale = math.sqrt(
            max(height_patches / self.base_patches, 1.0)
            * max(width_patches / self.base_patches, 1.0)
        )
        (cos_out, sin_out) = ([], [])
        for i in range(n_axes):
            common = dict(
                dim=self.axes_dim[i],
                pos=pos[:, i],
                theta=self.theta,
                freqs_dtype=freqs_dtype,
            )
            if i > 0 and pos[:, i].max().item() + 1 > self.base_patches:
                (cos, sin) = get_1d_rotary_pos_embed(
                    **common,
                    yarn=True,
                    max_pe_len=torch.tensor(
                        pos[:, i].max().item() + 1, dtype=freqs_dtype, device=pos.device
                    ),
                    ori_max_pe_len=self.base_patches,
                    current_timestep=self.current_timestep,
                    resolution_scale=resolution_scale,
                    selective_rope_strength=self.selective_rope_strength,
                    selective_rope_resolution_gate_start_scale=self.selective_rope_resolution_gate_start_scale,
                    selective_rope_resolution_gate_full_scale=self.selective_rope_resolution_gate_full_scale,
                    selective_rope_axis="height" if i == 1 else "width",
                )
            else:
                (cos, sin) = get_1d_rotary_pos_embed(**common)
            cos_out.append(cos)
            sin_out.append(sin)
        return (
            torch.cat(cos_out, dim=-1).to(ids.device),
            torch.cat(sin_out, dim=-1).to(ids.device),
        )


class FluxTransformer2DModel(
    ModelMixin,
    ConfigMixin,
    PeftAdapterMixin,
    FromOriginalModelMixin,
    FluxTransformer2DLoadersMixin,
    CacheMixin,
    AttentionMixin,
):
    """FLUX transformer with the final SPoC positional and attention controls."""

    _supports_gradient_checkpointing = True
    _no_split_modules = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    _repeated_blocks = ["FluxTransformerBlock", "FluxSingleTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: Optional[int] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 4096,
        pooled_projection_dim: int = 768,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int, int, int] = (16, 56, 56),
        selective_rope_strength: float = 0.45,
        selective_rope_resolution_gate_start_scale: float = 1.0,
        selective_rope_resolution_gate_full_scale: float = 2.0,
        selective_rope_geometry_region_grid: int = 12,
        selective_rope_geometry_warmup_frac: float = 0.05,
        selective_rope_geometry_ramp_end_frac: float = 0.22,
        selective_rope_geometry_ema_decay: float = 0.1,
        selective_rope_geometry_tail_start_frac: float = 0.4,
        selective_rope_geometry_local_scale_strength: float = 1.55,
        selective_rope_geometry_local_qk_power: float = 0.95,
    ):
        super().__init__()
        self.out_channels = out_channels or in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.pos_embed = FluxPosEmbed(
            theta=10000,
            axes_dim=axes_dims_rope,
            selective_rope_strength=selective_rope_strength,
            selective_rope_resolution_gate_start_scale=selective_rope_resolution_gate_start_scale,
            selective_rope_resolution_gate_full_scale=selective_rope_resolution_gate_full_scale,
            selective_rope_geometry_region_grid=selective_rope_geometry_region_grid,
            selective_rope_geometry_warmup_frac=selective_rope_geometry_warmup_frac,
            selective_rope_geometry_ramp_end_frac=selective_rope_geometry_ramp_end_frac,
            selective_rope_geometry_ema_decay=selective_rope_geometry_ema_decay,
            selective_rope_geometry_tail_start_frac=selective_rope_geometry_tail_start_frac,
            selective_rope_geometry_local_scale_strength=selective_rope_geometry_local_scale_strength,
            selective_rope_geometry_local_qk_power=selective_rope_geometry_local_qk_power,
        )
        text_time_guidance_cls = (
            CombinedTimestepGuidanceTextProjEmbeddings
            if guidance_embeds
            else CombinedTimestepTextProjEmbeddings
        )
        self.time_text_embed = text_time_guidance_cls(
            embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
        )
        self.context_embedder = nn.Linear(joint_attention_dim, self.inner_dim)
        self.x_embedder = nn.Linear(in_channels, self.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                FluxTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                FluxSingleTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                )
                for _ in range(num_single_layers)
            ]
        )
        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-06
        )
        self.proj_out = nn.Linear(
            self.inner_dim, patch_size * patch_size * self.out_channels, bias=True
        )
        self.gradient_checkpointing = False

    def reset_selective_rope_runtime_state(self) -> None:
        if hasattr(self.pos_embed, "reset_geometry_controller_state"):
            self.pos_embed.reset_geometry_controller_state()
        self.clear_local_selective_rope_attn_runtime()

    def clear_local_selective_rope_attn_runtime(self) -> None:
        for block in self.transformer_blocks:
            setattr(block.attn, "local_selective_runtime", None)
        for block in self.single_transformer_blocks:
            setattr(block.attn, "local_selective_runtime", None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        pooled_projections: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        controlnet_block_samples=None,
        controlnet_single_block_samples=None,
        return_dict: bool = True,
        controlnet_blocks_repeat: bool = False,
    ) -> Union[torch.Tensor, Transformer2DModelOutput]:
        """
        The [`FluxTransformer2DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, image_sequence_length, in_channels)`):
                Input `hidden_states`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_sequence_length, joint_attention_dim)`):
                Conditional embeddings (embeddings computed from the input conditions such as prompts) to use.
            pooled_projections (`torch.Tensor` of shape `(batch_size, projection_dim)`): Embeddings projected
                from the embeddings of input conditions.
            timestep ( `torch.LongTensor`):
                Used to indicate denoising step.
            block_controlnet_hidden_states: (`list` of `torch.Tensor`):
                A list of tensors that if specified are added to the residuals of transformer blocks.
            joint_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.transformer_2d.Transformer2DModelOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        normalized_timestep = _scalar_timestep_value(timestep)
        self.pos_embed.set_timestep(normalized_timestep)
        set_qk_contribution_timestep(normalized_timestep)
        if joint_attention_kwargs is not None:
            joint_attention_kwargs = joint_attention_kwargs.copy()
            lora_scale = joint_attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)
        elif (
            joint_attention_kwargs is not None
            and joint_attention_kwargs.get("scale", None) is not None
        ):
            logger.warning(
                "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
            )
        hidden_states = self.x_embedder(hidden_states)
        timestep = timestep.to(hidden_states.dtype) * 1000
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = (
            self.time_text_embed(timestep, pooled_projections)
            if guidance is None
            else self.time_text_embed(timestep, guidance, pooled_projections)
        )
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)
        if txt_ids.ndim == 3:
            logger.warning(
                "Passing `txt_ids` 3d torch.Tensor is deprecated.Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            txt_ids = txt_ids[0]
        if img_ids.ndim == 3:
            logger.warning(
                "Passing `img_ids` 3d torch.Tensor is deprecated.Please remove the batch dimension and pass it as a 2d torch Tensor"
            )
            img_ids = img_ids[0]
        img_positions = img_ids[:, 1:3] if img_ids.shape[1] >= 3 else img_ids[:, -2:]
        self.clear_local_selective_rope_attn_runtime()
        ids = torch.cat((txt_ids, img_ids), dim=0)
        image_rotary_emb = self.pos_embed(ids)
        set_qk_contribution_image_positions(img_positions)
        if (
            joint_attention_kwargs is not None
            and "ip_adapter_image_embeds" in joint_attention_kwargs
        ):
            ip_adapter_image_embeds = joint_attention_kwargs.pop(
                "ip_adapter_image_embeds"
            )
            ip_hidden_states = self.encoder_hid_proj(ip_adapter_image_embeds)
            joint_attention_kwargs.update({"ip_hidden_states": ip_hidden_states})
        for index_block, block in enumerate(self.transformer_blocks):
            set_qk_contribution_layer(f"double_{index_block}")
            current_image_rotary_emb = image_rotary_emb
            block.attn.local_selective_runtime = (
                self.pos_embed.build_local_selective_runtime(
                    hidden_states, img_positions
                )
            )
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                (encoder_hidden_states, hidden_states) = (
                    self._gradient_checkpointing_func(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        current_image_rotary_emb,
                        joint_attention_kwargs,
                    )
                )
            else:
                (encoder_hidden_states, hidden_states) = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=current_image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            if controlnet_block_samples is not None:
                interval_control = len(self.transformer_blocks) / len(
                    controlnet_block_samples
                )
                interval_control = int(np.ceil(interval_control))
                if controlnet_blocks_repeat:
                    hidden_states = (
                        hidden_states
                        + controlnet_block_samples[
                            index_block % len(controlnet_block_samples)
                        ]
                    )
                else:
                    hidden_states = (
                        hidden_states
                        + controlnet_block_samples[index_block // interval_control]
                    )
        for index_block, block in enumerate(self.single_transformer_blocks):
            set_qk_contribution_layer(f"single_{index_block}")
            current_image_rotary_emb = image_rotary_emb
            block.attn.local_selective_runtime = (
                self.pos_embed.build_local_selective_runtime(
                    hidden_states, img_positions
                )
            )
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                (encoder_hidden_states, hidden_states) = (
                    self._gradient_checkpointing_func(
                        block,
                        hidden_states,
                        encoder_hidden_states,
                        temb,
                        current_image_rotary_emb,
                        joint_attention_kwargs,
                    )
                )
            else:
                (encoder_hidden_states, hidden_states) = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    temb=temb,
                    image_rotary_emb=current_image_rotary_emb,
                    joint_attention_kwargs=joint_attention_kwargs,
                )
            if controlnet_single_block_samples is not None:
                interval_control = len(self.single_transformer_blocks) / len(
                    controlnet_single_block_samples
                )
                interval_control = int(np.ceil(interval_control))
                hidden_states = (
                    hidden_states
                    + controlnet_single_block_samples[index_block // interval_control]
                )
        self.clear_local_selective_rope_attn_runtime()
        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)
        set_qk_contribution_layer(None)
        set_qk_contribution_image_positions(None)
        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

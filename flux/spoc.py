"""Paper configuration and pipeline construction for SPoC."""

from pathlib import Path


def transformer_kwargs():
    """Fixed Blend + Regional Axis Gain settings used in the paper."""
    return dict(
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
    )


def routing_kwargs(width, height):
    """Fine/coarse Route settings, with delayed routing on rectangles."""
    rectangular = width != height
    return dict(
        ba_ucb_router=True,
        ba_ucb_block_size=16,
        ba_ucb_top_k=8,
        ba_ucb_strength=0.08,
        ba_ucb_value_strength=0.04,
        ba_ucb_coarse_block_size=32,
        ba_ucb_coarse_top_k=4,
        ba_ucb_coarse_strength=0.03,
        ba_ucb_coarse_value_strength=0.01,
        ba_ucb_beta=0.5,
        ba_ucb_timestep_start=0.85 if rectangular else 1.0,
        ba_ucb_timestep_full=0.35 if rectangular else 1.0,
    )


def load_pipeline(checkpoint="BxuanZ/FLUX-RS", device="cuda", model_cpu_offload=False):
    """Load SPoC from a full Diffusers checkpoint directory or Hub model ID.

    Keep the returned pipeline alive across prompts. Before each independent
    image, call ``pipe.transformer.reset_selective_rope_runtime_state()``.
    """
    import torch
    from flux.pipeline_flux import FluxPipeline
    from flux.transformer_flux import FluxTransformer2DModel

    checkpoint = str(checkpoint)
    if Path(checkpoint).expanduser().is_dir():
        checkpoint = str(Path(checkpoint).expanduser().resolve())
    transformer = FluxTransformer2DModel.from_pretrained(
        checkpoint,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        **transformer_kwargs(),
    )
    pipe = FluxPipeline.from_pretrained(
        checkpoint, transformer=transformer, torch_dtype=torch.bfloat16
    )
    if model_cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    return pipe

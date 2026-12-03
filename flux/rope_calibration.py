import torch


def compute_resolution_gate(resolution_scale, start_scale=1.0, full_open_scale=2.0):
    scale = max(float(resolution_scale), 1.0)
    start_scale = max(float(start_scale), 1.0)
    full_open_scale = max(float(full_open_scale), 1.0)
    if scale <= start_scale:
        return 0.0
    if full_open_scale <= start_scale or scale >= full_open_scale:
        return 1.0
    progress = (scale - start_scale) / (full_open_scale - start_scale)
    progress = min(max(progress, 0.0), 1.0)
    return progress * progress * (3.0 - 2.0 * progress)


def apply_selective_rope_intervention(
    freqs,
    freqs_base,
    selected_pairs,
    strength=0.45,
    spatial_scale=1.0,
    resolution_gate_start_scale=1.0,
    resolution_gate_full_scale=2.0,
):
    if strength <= 0.0 or not selected_pairs:
        return freqs
    gate = compute_resolution_gate(
        spatial_scale,
        start_scale=resolution_gate_start_scale,
        full_open_scale=resolution_gate_full_scale,
    )
    if gate <= 0.0:
        return freqs
    mask = torch.zeros_like(freqs)
    valid_pairs = [index for index in selected_pairs if 0 <= index < freqs.shape[0]]
    if not valid_pairs:
        return freqs
    mask[valid_pairs] = float(strength)
    blend_mask = torch.clamp(mask * float(gate), 0.0, 1.0)
    return freqs + blend_mask * (freqs_base - freqs)

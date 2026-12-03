"""Generate remote-sensing images using the paper's complete SPoC method."""

import argparse
import json
import os
from pathlib import Path

from flux.spoc import load_pipeline, routing_kwargs, transformer_kwargs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", default=None, help="Text description of the scene")
    prompts.add_argument("--prompt_file", type=Path, help="UTF-8 text, one prompt per line")
    parser.add_argument("--ckpt_path", default="BxuanZ/FLUX-RS", help="Hub model ID or full local Diffusers checkpoint")
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--height", type=int, default=1536)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--seed", type=int, default=42, help="Same seed for every prompt, as in the paper")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--skip_existing", action="store_true", help="Skip outputs with matching generation metadata")
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--model_cpu_offload", action="store_true", help="Explicitly offload modules to CPU; default keeps the pipeline on GPU")
    args = parser.parse_args(argv)
    if min(args.width, args.height) <= 0 or args.width % 16 or args.height % 16:
        parser.error("width and height must be positive multiples of 16")
    if args.steps <= 0:
        parser.error("steps must be positive")
    return args


def load_prompts(args):
    if args.prompt_file is not None:
        prompts = [line.strip() for line in args.prompt_file.expanduser().read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        prompts = [(args.prompt or "A satellite image of a coastal city with dense buildings, a harbor, and connecting roads.").strip()]
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("At least one non-empty prompt is required.")
    return prompts


def main():
    args = parse_args()
    prompts = load_prompts(args)
    out_dir = args.out_dir.expanduser() / f"{args.width}x{args.height}"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, prompt in enumerate(prompts, start=1):
        path = out_dir / f"spoc_{index:04d}_seed{args.seed}.png"
        metadata = dict(
            prompt=prompt, checkpoint=args.ckpt_path, width=args.width,
            height=args.height, steps=args.steps, guidance_scale=args.guidance_scale,
            seed=args.seed, transformer=transformer_kwargs(),
            routing=routing_kwargs(args.width, args.height),
            model_cpu_offload=args.model_cpu_offload,
        )
        # Normalize tuples to JSON arrays before comparing saved configurations.
        metadata = json.loads(json.dumps(metadata))
        meta_path = path.with_suffix(".json")
        if args.skip_existing and path.exists() and meta_path.exists():
            if json.loads(meta_path.read_text(encoding="utf-8")) == metadata:
                print(f"Skip: {path}")
                continue
        jobs.append((path, meta_path, metadata))
    if not jobs:
        return

    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("SPoC generation requires an available CUDA GPU.")
    print("Memory mode: " + ("model CPU offload" if args.model_cpu_offload else "full pipeline resident on GPU"))
    pipe = load_pipeline(args.ckpt_path, str(device), args.model_cpu_offload)
    for path, meta_path, metadata in jobs:
        pipe.transformer.reset_selective_rope_runtime_state()
        with torch.inference_mode():
            image = pipe(
                metadata["prompt"], width=args.width, height=args.height,
                num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
                generator=torch.Generator(device=device).manual_seed(args.seed),
                joint_attention_kwargs=routing_kwargs(args.width, args.height),
            ).images[0]
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
        image.save(temporary)
        temporary.replace(path)
        temporary_metadata = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.tmp")
        temporary_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary_metadata.replace(meta_path)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()

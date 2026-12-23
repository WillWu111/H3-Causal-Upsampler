"""Double the spatial resolution of a saved tensor of normalized H3 latents."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from . import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(prog="python -m h3_causal", description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local .safetensors or .pt file")
    parser.add_argument("--input", required=True, type=Path, help="Normalized [B,24,T,H,W] tensor (.pt)")
    parser.add_argument("--output", required=True, type=Path, help="Destination tensor (.pt)")
    parser.add_argument("--chunk-size", type=int, choices=(1, 5), default=5,
                        help="New latent frames per call (default: 5)")
    parser.add_argument("--device", default="cpu", help="e.g. cpu, cuda:0 or npu:0")
    parser.add_argument("--bf16", action="store_true", help="BF16 input and autocast on supported hardware")
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.checkpoint.resolve()}:
        parser.error("Choose a different output path to protect the input and checkpoint")

    x = torch.load(args.input, map_location="cpu", weights_only=True)
    if not isinstance(x, torch.Tensor) or x.ndim != 5 or x.size(1) != 24 or not x.is_floating_point():
        parser.error("Expected a floating-point [B,24,T,H,W] tensor saved with torch.save")
    if min(x.shape) < 1:
        parser.error("All input dimensions must be positive")

    model = load_model(args.checkpoint, device=args.device)
    device = next(model.parameters()).device
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    precision = torch.autocast(device.type, dtype=dtype) if args.bf16 else nullcontext()
    # Only the current chunk and the temporal features need to stay on the accelerator.
    state = None
    with precision:
        for start in range(0, x.size(2), args.chunk_size):
            chunk = x[:, :, start:start + args.chunk_size].to(device=device, dtype=dtype)
            out, state = model.forward_chunk(chunk.contiguous(), state)
            if start == 0:
                y = torch.empty(*x.shape[:3], *out.shape[-2:], dtype=out.dtype, device="cpu")
            y[:, :, start:start + out.size(2)].copy_(out)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(y, args.output)
    print(f"Saved {tuple(y.shape)} {y.dtype} to {args.output}")


if __name__ == "__main__":
    main()

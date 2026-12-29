"""Incremental 2× upsampling and temporal decoding for MiniMax H3 video."""

from collections.abc import Iterable, Iterator

import torch

from .vae import decode_with_tile_fix


def _check_chunk(x):
    if (not isinstance(x, torch.Tensor) or x.ndim != 5 or x.size(1) != 24
            or min(x.shape) < 1 or not x.is_floating_point()):
        raise ValueError("Expected floating-point H3 latents [B,24,T,H,W]")


def _windows(model, latents, chunk_size):
    """Stop at each decode boundary even when a producer supplies a larger block."""
    if type(chunk_size) is not int or chunk_size not in (1, 5):
        raise ValueError("chunk_size must be 1 or 5")
    length_error = "Expected 7 + 5*n latent frames for a complete H3 video (n >= 0)"
    if isinstance(latents, torch.Tensor):
        _check_chunk(latents)
        if latents.size(2) < 7 or (latents.size(2) - 7) % 5:
            raise ValueError(length_error)
        latents = (latents,)

    param = next(model.parameters())
    dtype = param.dtype
    if torch.is_autocast_enabled(param.device.type):
        dtype = torch.get_autocast_dtype(param.device.type)
    state = None
    parts = []
    needed = 7
    total = 0
    for block in latents:
        _check_chunk(block)
        total += block.size(2)
        start = 0
        while start < block.size(2):
            size = min(needed, chunk_size, block.size(2) - start)
            x = block.narrow(2, start, size).to(device=param.device, dtype=dtype)
            y, state = model.forward_chunk(x.contiguous(), state)
            parts.append(y)
            del x, y
            start += size
            needed -= size
            if needed == 0:
                window = torch.cat(parts, dim=2)
                # Copy the overlap so a view cannot keep the entire window alive.
                parts = [window[:, :, -2:].clone()]
                needed = 5
                yield window
                del window
    if total < 7 or needed != 5:
        raise ValueError(length_error)


@torch.no_grad()
def stream_decode(model, vae, latents: torch.Tensor | Iterable[torch.Tensor], *,
                  chunk_size: int = 5, tile_fix: bool = False) -> Iterator[torch.Tensor]:
    """Yield RGB batches from normalized, low-resolution H3 video latents.

    Pass an eval-mode upsampler, a Diffusers AutoencoderKLMiniMaxH3 and either a
    [B,24,T,H,W] tensor or an iterable of consecutive, non-overlapping tensors.
    Each call starts a fresh clip. The total length must be 7 + 5*n. An invalid
    live stream raises when it ends, possibly after earlier batches were emitted.

    The first seven latent frames produce 17 video frames, then every five new
    latents produce 17 more. Exhaust the iterator to get the final five frames.
    Output is float32 RGB [B,3,T,H,W] in [0,1] on the VAE device. The upsampler
    is causal. The VAE uses all seven latent frames inside each window.
    """
    geometry = (getattr(vae, "tokens_chunk_size", None), getattr(vae, "token_overlap", None),
                getattr(vae, "frame_overlap", None))
    if geometry != (5, 2, 5) or not callable(getattr(vae, "_blend", None)):
        raise ValueError("Expected a Diffusers MiniMax H3 video VAE with 7-frame windows")

    def vector(values):
        return torch.as_tensor(values, device=vae.device, dtype=torch.float32).view(1, -1, 1, 1, 1)

    mean, std = vector(vae.config.latents_mean), vector(vae.config.latents_std)
    if mean.numel() != 24 or std.numel() != 24:
        raise ValueError("Expected 24 per-channel H3 latent means and standard deviations")
    conv = getattr(vae, "post_quant_conv", None)
    input_dtype = conv.weight.dtype if conv is not None else vae.dtype
    pixel_mean = vector((0.485, 0.456, 0.406))
    pixel_std = vector((0.229, 0.224, 0.225))

    def rgb(raw):
        return (raw.float() * pixel_std + pixel_mean).clamp_(0, 1)

    tail = None
    for window in _windows(model, latents, chunk_size):
        z = window.to(device=vae.device, dtype=torch.float32) * std + mean
        if not torch.is_autocast_enabled(z.device.type):
            z = z.to(input_dtype)
        if tile_fix:
            raw = decode_with_tile_fix(vae, z, return_dict=False)[0]
        else:
            raw = vae.decode(z, return_dict=False)[0]
        if raw.ndim != 5 or raw.shape[1:3] != (3, 22):
            raise ValueError("Expected 22 video frames from seven H3 latents")

        # Blend decoder values before RGB clipping, just like full-clip H3 decode.
        head = raw[:, :, :17]
        if tail is not None:
            head = vae._blend(tail, head, 5, dim=-3)
        tail = raw[:, :, 17:].clone()
        frames = rgb(head)
        del raw, head, z, window
        yield frames
        del frames
    yield rgb(tail)

<h1 align="center">H3-Causal-Upsampler</h1>

<p align="center">
  <a href="https://huggingface.co/yunfengWu/H3_Causal_Upsampler"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FyunfengWu%2FH3_Causal_Upsampler%3Fexpand%3DdownloadsAllTime&amp;query=%24.downloadsAllTime&amp;label=Hugging%20Face&amp;color=FFD21E&amp;suffix=%20downloads&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face downloads"></a>
  <a href="https://www.modelscope.cn/models/WillWu111/H3_Causal_Upsampler"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fmodelscope.cn%2Fapi%2Fv1%2Fmodels%2FWillWu111%2FH3_Causal_Upsampler&amp;query=%24.Data.Downloads&amp;label=ModelScope&amp;color=6544FF&amp;suffix=%20downloads" alt="ModelScope downloads"></a>
</p>

A **plug-and-play generative upsampler** for streaming MiniMax H3 video. It doubles the width and height of each incoming latent frame and adds fine detail, leaving less work for the refiner.

<img src="assets/raccoons-2x.gif" width="100%" alt="Two raccoon clips comparing LBH, H3-Causal-Upsampler, bicubic interpolation and LTX">

### Detail comparisons

Compare the fur and whiskers across four methods. **Ours is at the top right.** Click to enlarge.

| Guitar · 4× | Trumpet · 2× |
| :---: | :---: |
| [![Four upsamplers compared on the guitarist’s eyes and fur](assets/guitar-face.png)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/guitar-face.png) | [![Four upsamplers compared on the trumpeter’s face and whiskers](assets/face.png)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/face.png) |

### Purpose

Our goal is to let a lightweight refiner start working while the generator is still producing the video. The upsampler connects the two directly in H3 latent space, skipping the `decode → pixel upscale → encode` round trip.

1. **Generate at low resolution** — Feed normalized latents from your existing H3-based video generator directly into the upsampler as they arrive.
2. **Upsample and generate detail on the fly** — The model doubles the width and height of each latent frame and synthesizes fine textures using only the current frame and past context.
3. **Finish with a lightweight refiner** — In our experiments, the more detail the upsampler generated, the less the refiner had to reconstruct. Even a very small model was often enough to complete the super-resolution step.

## Streaming modes

- **Frame by frame** — Upsample each latent frame as soon as it arrives for the lowest latency.
- **In chunks** — Process up to five latent frames per call for higher throughput. The last chunk can be shorter.

Both modes cache past features across calls. Even within a chunk, each output depends only on the current and earlier latent frames.

## ComfyUI

1. Install this GitHub repository under `ComfyUI/custom_nodes/H3-Causal-Upsampler/`. If you already cloned it, run `git pull` inside the repository. Check that `__init__.py` is directly inside that folder.
2. Download [model.safetensors](https://huggingface.co/yunfengWu/H3_Causal_Upsampler/resolve/main/model.safetensors) and save it as `ComfyUI/models/latent_upscale_models/H3-Causal-Upsampler/model.safetensors`. Create the subfolder if needed.
3. Restart ComfyUI, search for **H3 Causal Upsampler (2x)**, and select the file in the node. It loads the weights directly. Skip the built-in **Load Latent Upscale Model** node.

Connect the MiniMax H3 sampler's **LATENT** output to **samples**. Send the result to your refiner or H3 VAE decoder. For joint video/audio latents, the node passes audio through unchanged. Use **Separate AV Latent** before decoding the video.

Choose `5` for throughput or `1` for lower peak memory. The node processes one clip per run and resets its temporal cache between runs.

## Download from Hugging Face

Download the model configuration and weights together with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```bash
hf download yunfengWu/H3_Causal_Upsampler config.json model.safetensors --local-dir ./h3-2x
```

## Optional VAE tile fix for Diffusers

If you see rectangular seams where four decode tiles meet, try [`decode_with_tile_fix`](h3_causal/vae.py) with Diffusers' `AutoencoderKLMiniMaxH3`. It blends all four tiles at the intersection. The fix applies only to that decode call. The upsampler, encoder, and ComfyUI node keep their existing behavior.

Replace `vae.decode(z)` in your video pipeline with the call below. Use the same device and precision settings as usual.

```python
from h3_causal.vae import decode_with_tile_fix

video = decode_with_tile_fix(vae, z).sample
```

Pass a complete, **denormalized** video latent sequence in `z`. The streaming chunk size applies to the upsampler only.

<details>
<summary>Starting from normalized upsampler output?</summary>

With `upscaled` on the VAE device, undo per-channel normalization once before decoding.

```python
import torch

mean = torch.as_tensor(vae.config.latents_mean, device=upscaled.device).view(1, -1, 1, 1, 1)
std = torch.as_tensor(vae.config.latents_std, device=upscaled.device).view(1, -1, 1, 1, 1)
z = (upscaled.float() * std + mean).to(vae.dtype)
```

</details>

With tiling disabled, the helper calls the original decoder directly. Fine grid artifacts can still occur within individual tiles. Tested with Diffusers 0.43.0.

## Citation

```bibtex
@misc{wu2026h3causalupsampler,
  title        = {{H3-Causal-Upsampler}},
  author       = {Wu, Yunfeng},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/WillWu111/H3-Causal-Upsampler}
}
```

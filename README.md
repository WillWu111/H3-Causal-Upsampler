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

### Stream RGB with Diffusers

[`stream_decode`](h3_causal/stream.py) pairs the upsampler with a MiniMax H3 video VAE. It yields **17 RGB frames after the first 7 latents**, then 17 more for every 5 new latents. Exhaust the iterator to receive the final 5 frames. The VAE can see the entire seven-latent window.

<details>
<summary>Python example</summary>

Use your pipeline’s Diffusers `AutoencoderKLMiniMaxH3` as `vae`. Pass normalized low-resolution video latents as a `[B, 24, T, H, W]` tensor or a live iterable of consecutive blocks. Send each latent once. A clip must contain `7 + 5*n` latents for `n ≥ 0`. For example, 12 latents yield batches of 17, 17 and 5 frames.

```python
from h3_causal import load_model, stream_decode

model = load_model("h3-2x/model.safetensors", device=vae.device)
for rgb in stream_decode(model, vae, latents, chunk_size=5, tile_fix=True):
    # Send each batch to your writer or preview as soon as it arrives.
    print(rgb.shape)  # [B, 3, frames, height, width], float32 RGB in [0, 1]
```

Use your pipeline’s usual autocast settings. Set `chunk_size=1` for frame-by-frame upsampling. The VAE window stays the same. The optional `tile_fix` applies the spatial seam fix described below. The ComfyUI workflow still returns a complete clip.

</details>

## ComfyUI

Save the [H3 text-to-video workflow (JSON)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/example_workflows/H3-Causal-Upsampler-2x.json) and drag it onto the canvas after setup (672×384 → 1344×768, original audio).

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

<details>
<summary>Decoding with Diffusers (optional)</summary>

With Diffusers’ `AutoencoderKLMiniMaxH3`, [`decode_with_tile_fix`](h3_causal/vae.py) can soften seams where four tiles meet. It affects only the current decode call and leaves the ComfyUI node unchanged.

If you already have the complete latent sequence `z` for `vae.decode(z)`, skip to the second snippet. Otherwise, denormalize the full `upscaled` sequence once on the VAE device.

```python
import torch

mean = torch.as_tensor(vae.config.latents_mean, device=upscaled.device).view(1, -1, 1, 1, 1)
std = torch.as_tensor(vae.config.latents_std, device=upscaled.device).view(1, -1, 1, 1, 1)
z = (upscaled.float() * std + mean).to(vae.dtype)
```

Use your usual device and precision settings for decoding.

```python
from h3_causal.vae import decode_with_tile_fix

video = decode_with_tile_fix(vae, z).sample
```

With tiling disabled, the helper calls the original decoder directly. Fine grid artifacts can still occur within individual tiles. Tested with Diffusers 0.43.0.

</details>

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

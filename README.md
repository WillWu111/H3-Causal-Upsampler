# H3-Causal-Upsampler

H3-Causal-Upsampler is a **plug-and-play generative upsampler** for streaming video models that use MiniMax H3 latents. It doubles the spatial resolution of each incoming latent frame and adds fine detail, leaving less work for the downstream refiner.

[![Four-way comparison of two raccoons playing guitar and trumpet](assets/raccoons.gif)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/raccoons.mp4)

[Full comparison video (MP4, 28.75 s)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/raccoons.mp4)

### Purpose

Our goal is to let a lightweight refiner start working while the generator is still producing the video. The upsampler connects the two directly in H3 latent space, skipping the `decode → pixel upscale → encode` round trip.

1. **Generate at low resolution** — Feed normalized latents from your existing H3-based video generator directly into the upsampler as they arrive.
2. **Upsample and generate detail on the fly** — The model doubles the width and height of each latent frame and synthesizes fine textures using only the current frame and past context.
3. **Finish with a lightweight refiner** — In our experiments, the more detail the upsampler generated, the less the refiner had to reconstruct. Even a very small model was often enough to complete the super-resolution step.

## Streaming modes

- **Frame by frame** — Upsample each latent frame as soon as it arrives for the lowest latency.
- **In chunks** — Process up to five latent frames per call for higher throughput. The last chunk can be shorter.

Both modes cache past features across calls. Even within a chunk, each output depends only on the current and earlier latent frames.

## Performance

We benchmarked the guitar clip at **672×384 → 1344×768** on one Ascend 910B3 with BF16 autocast. Both streaming modes produced identical output latents on this clip.

| Upsampler | Inference mode | Video FPS | Peak device memory |
| --- | --- | ---: | ---: |
| LBH 3D | Full clip | 287.1 | 4.21 GiB |
| H3-Causal-Upsampler | 1 latent frame per call | 130.6 | **1.37 GiB** |
| H3-Causal-Upsampler | Up to 5 latent frames per call | **306.4** | 1.52 GiB |

We divide 345 video frames (102 latent frames) by the median upsampling time over three runs after warm-up. Timing excludes VAE encoding, decoding, and file I/O. We measured peak memory with each model loaded separately, including the model, input, intermediate tensors, and output.

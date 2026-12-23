# H3-Causal-Upsampler

We built H3-Causal-Upsampler for streaming video generators that use MiniMax H3 latents. It doubles the spatial resolution of each latent frame without looking ahead, so a downstream refiner can start working while the generator is still producing the video.

In our experiments, **a better upsampler let us use a smaller refiner**. When the upsampler preserved more structure and fine detail, the refiner had less to reconstruct. Even a very small refiner was often enough to produce sharp, high-resolution video.

[![Four-way comparison of two raccoons playing guitar and trumpet](assets/raccoons.gif)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/raccoons.mp4)

[Full comparison video (MP4, 28.75 s)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/raccoons.mp4)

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

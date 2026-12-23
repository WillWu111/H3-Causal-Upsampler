# H3-Causal-Upsampler

We built H3-Causal-Upsampler for streaming video generators that use MiniMax H3 latents. It doubles the spatial resolution of each latent frame without looking ahead, so a downstream refiner can start working while the generator is still producing the video.

In our experiments, **a better upsampler let us use a smaller refiner**. When the upsampler preserved more structure and fine detail, the refiner had less to reconstruct. Even a very small refiner was often enough to produce sharp, high-resolution video.

[![Four-way comparison of two raccoons playing guitar and trumpet](assets/long.gif?v=2)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/long.mp4?v=2)

[Full comparison video (MP4, 28.75 s)](https://raw.githubusercontent.com/WillWu111/H3-Causal-Upsampler/main/assets/long.mp4?v=2)

## Streaming modes

- **Frame by frame** — Upsample each latent frame as soon as it arrives for the lowest latency.
- **In chunks** — Process up to five latent frames per call for higher throughput. The last chunk can be shorter.

Both modes cache past features across calls. Even within a chunk, each output depends only on the current and earlier latent frames.

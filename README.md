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

## Performance

We benchmarked the guitar clip at **672×384 → 1344×768** on one Ascend 910B3 with BF16 autocast. Both streaming modes produced identical output latents on this clip.

| Upsampler | Video FPS | Peak memory |
| --- | ---: | ---: |
| LBH 3D · full clip | 287.1 | 4.21 GiB |
| Ours · 1 latent frame | 130.6 | **1.37 GiB** |
| Ours · up to 5 latent frames | **306.4** | 1.52 GiB |

We divide 345 video frames (102 latent frames) by the median upsampling time over three runs after warm-up. Timing excludes VAE encoding, decoding, and file I/O. Peak device memory includes the model, input, intermediate tensors, and output, measured with each model loaded separately.

*The demo and measurements use an earlier checkpoint of the same architecture.*

## Download from Hugging Face

Download the model configuration and weights together with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```bash
hf download yunfengWu/H3_Causal_Upsampler config.json model.safetensors --local-dir ./h3-2x
```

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

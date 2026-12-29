"""CPU tests for the streaming H3 upsampler and VAE boundary."""

import unittest
from itertools import accumulate
from types import SimpleNamespace

import torch

from h3_causal import CausalVideoLatentResizer, stream_decode
from h3_causal.vae import decode_with_tile_fix


class Upsampler(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(1.0))
        self.calls = []

    def forward_chunk(self, x, state=None):
        self.calls.append((x.size(2), state))
        y = (x + self.bias).repeat_interleave(2, -2).repeat_interleave(2, -1)
        return y, (state or 0) + x.size(2)


class Decoder(torch.nn.Module):
    device = torch.device("cpu")
    dtype = torch.float64
    use_tiling = False
    tokens_chunk_size, token_overlap, frame_overlap = 5, 2, 5
    config = SimpleNamespace(latents_mean=list(range(24)), latents_std=[2.0] * 24)

    def __init__(self):
        super().__init__()
        self.windows = []
        self.blends = []

    def decode(self, z, return_dict=True):
        assert not return_dict
        self.windows.append(z.clone())
        # Opposite extremes on the two sides reveal clipping before blending.
        frames = z.new_full((z.size(0), 3, 22, *z.shape[-2:]), len(self.windows) - 1)
        frames[:, :, :5] = -5
        frames[:, :, -5:] = 5
        return (frames,)

    def _blend(self, a, b, extent, dim):
        self.blends.append((extent, dim))
        ramp = torch.arange(extent, dtype=b.dtype).view(1, 1, -1, 1, 1) / extent
        mixed = torch.lerp(a[:, :, -extent:], b[:, :, :extent], ramp)
        return torch.cat((mixed, b[:, :, extent:]), dim=dim)


def latents(n):
    return torch.arange(n, dtype=torch.float32).view(1, 1, n, 1, 1).expand(2, 24, n, 1, 2)


class DecodeStreamTests(unittest.TestCase):
    def test_emits_before_reading_next_window(self):
        model, vae = Upsampler().eval(), Decoder().eval()
        received = []

        def source():
            for part in latents(12).split([5, 2, 5], dim=2):
                received.append(part.size(2))
                yield part

        stream = iter(stream_decode(model, vae, source()))
        self.assertEqual(next(stream).size(2), 17)
        self.assertEqual(received, [5, 2])
        self.assertEqual(model.calls, [(5, None), (2, 5)])
        self.assertEqual(next(stream).size(2), 17)
        self.assertEqual(model.calls[-1], (5, 7))
        self.assertEqual(next(stream).size(2), 5)
        with self.assertRaises(StopIteration):
            next(stream)

    def test_windows_and_rgb_in_both_modes(self):
        x = latents(17)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        seam = [5, 3, 1, -1, -3]
        values = [-5] * 5 + [0] * 12 + seam + [1] * 12 + seam + [2] * 12 + [5] * 5
        rgb = (torch.tensor(values).view(1, 1, -1, 1, 1) * std + mean).clamp(0, 1)
        z = (x[..., :1].double() + 1) * 2 + torch.arange(24).view(1, -1, 1, 1, 1)
        for size in (1, 5):
            with self.subTest(chunk_size=size):
                model, vae = Upsampler().eval(), Decoder().eval()
                parts = list(stream_decode(model, vae, x, chunk_size=size, tile_fix=True))
                self.assertEqual([p.size(2) for p in parts], [17, 17, 17, 5])
                torch.testing.assert_close(torch.cat(parts, 2), rgb.expand(2, 3, 56, 2, 4))
                self.assertEqual(vae.blends, [(5, -3), (5, -3)])
                self.assertEqual(len(vae.windows), 3)
                for start, window in zip((0, 5, 10), vae.windows):
                    torch.testing.assert_close(window, z[:, :, start:start + 7].expand(2, 24, 7, 2, 4))
                lengths = [1] * 17 if size == 1 else [5, 2, 5, 5]
                states = [None, *accumulate(lengths[:-1])]
                self.assertEqual(model.calls, list(zip(lengths, states)))

    def test_complete_windows_only(self):
        for n in (0, 1, 2, 6, 7, 8, 11, 12, 13):
            x = latents(n)
            for source in (x, iter(x.split(3, dim=2)) if n else iter(())):
                with self.subTest(length=n, tensor=torch.is_tensor(source)):
                    model, vae = Upsampler().eval(), Decoder().eval()
                    if n in (7, 12):
                        stream = stream_decode(model, vae, source)
                        self.assertEqual(sum(p.size(2) for p in stream), 22 if n == 7 else 39)
                    else:
                        with self.assertRaises(ValueError):
                            list(stream_decode(model, vae, source))

    def test_invalid_chunk_size(self):
        for size in (0, 2, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                list(stream_decode(Upsampler().eval(), Decoder().eval(), latents(7), chunk_size=size))

    @torch.inference_mode()
    def test_diffusers_matches_whole_clip(self):
        try:
            from diffusers import AutoencoderKLMiniMaxH3
        except ImportError:
            self.skipTest("Optional Diffusers MiniMax H3 VAE unavailable")

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = CausalVideoLatentResizer(channels=32, blocks=2, embed_dim=32).eval()
        vae = AutoencoderKLMiniMaxH3(
            block_out_channels=(8,) * 6, layers_per_block=1, norm_num_groups=4,
            decoder_num_layers=1, decoder_num_attention_heads=2,
            decoder_attention_head_dim=16, decoder_ffn_mult=2,
        ).eval()
        vae.enable_tiling(tile_sample_min_height=64, tile_sample_min_width=64,
                          tile_sample_min_overlap_height=16, tile_sample_min_overlap_width=16)
        x = torch.randn(1, 24, 12, 3, 3)
        z = model(x, chunk_size=1)  # The tiny VAE uses zero mean and unit std.
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        for fix in (False, True):
            with self.subTest(tile_fix=fix):
                raw = decode_with_tile_fix(vae, z).sample if fix else vae.decode(z).sample
                expected = (raw * std + mean).clamp(0, 1)
                parts = list(stream_decode(model, vae, x.split(4, dim=2), chunk_size=1, tile_fix=fix))
                torch.testing.assert_close(torch.cat(parts, dim=2), expected)


if __name__ == "__main__":
    unittest.main()

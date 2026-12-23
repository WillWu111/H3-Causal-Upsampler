"""CPU regression tests for optional MiniMax H3 decoder tile stitching."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from h3_causal.vae import decode_with_tile_fix


class TileDecoder(torch.nn.Module):
    """Exercise the Diffusers call pattern without loading a VAE."""

    use_tiling = True

    @staticmethod
    def _blend(a, b, extent, dim):
        assert extent > 0
        w = torch.arange(extent, dtype=b.dtype) / extent
        if dim == -2:
            w = w[:, None]
        overlap = torch.lerp(a.narrow(dim, -extent, extent), b.narrow(dim, 0, extent), w)
        return torch.cat((overlap, b.narrow(dim, extent, b.size(dim) - extent)), dim=dim)

    def _stitch_tiles(self, tiles, heights, widths):
        return tiles[0][0]  # Sentinel for the unmodified path.

    def decode(self, z, return_dict=True):
        sample = self._stitch_tiles(*z) if self.use_tiling else z
        return SimpleNamespace(sample=sample) if return_dict else (sample,)


class TileTests(unittest.TestCase):
    def test_four_way_weights(self):
        # Two rows and columns with unequal vertical and horizontal overlaps.
        # A separate pair of ramps gives the exact answer over the whole image.
        def tile(value):
            return torch.full((1, 3, 2, 5, 6), value, dtype=torch.float64)

        tiles = [[tile(1), tile(7)], [tile(13), tile(4)]]
        vae = TileDecoder()
        values = (tiles, [2], [3])
        output = decode_with_tile_fix(vae, values).sample
        v = ((torch.arange(8, dtype=torch.float64) - 3) / 2).clamp(0, 1)[:, None]
        u = ((torch.arange(9, dtype=torch.float64) - 3) / 3).clamp(0, 1)
        expected = (1 - v) * ((1 - u) + 7 * u) + v * (13 * (1 - u) + 4 * u)
        self.assertEqual(output.shape, (1, 3, 2, 8, 9))
        torch.testing.assert_close(output, expected.expand_as(output))
        self.assertIs(vae.decode(values).sample, tiles[0][0])
        self.assertNotIn("_stitch_tiles", vars(vae))

    def test_variable_and_zero_overlaps(self):
        # Stitch overlapping views of the same data to recover the original.
        x = torch.randn(2, 3, 2, 13, 15)
        tiles = [[x[..., y:y+5, x0:x0+6] for x0 in (0, 5, 9)] for y in (0, 5, 8)]
        decoded, = decode_with_tile_fix(TileDecoder(), (tiles, [0, 2], [1, 2]), return_dict=False)
        torch.testing.assert_close(decoded, x)

    def test_disabled_and_unsupported(self):
        vae = TileDecoder()
        vae.use_tiling = False
        x = torch.randn(1, 3, 2, 5, 6)
        self.assertIs(decode_with_tile_fix(vae, x).sample, x)
        with self.assertRaises(TypeError):
            decode_with_tile_fix(object(), x)

    def test_exception_leaves_original_intact(self):
        vae = TileDecoder()
        x = torch.ones(1, 3, 2, 5, 6)
        with patch.object(vae, "_blend", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                decode_with_tile_fix(vae, ([[x, x]], [], [2]))
        self.assertNotIn("_stitch_tiles", vars(vae))

    def test_rejects_wrapper_bound_to_another_decoder(self):
        wrapper = TileDecoder()
        wrapper.decode = TileDecoder().decode
        with self.assertRaisesRegex(TypeError, "unwrapped"):
            decode_with_tile_fix(wrapper, None)

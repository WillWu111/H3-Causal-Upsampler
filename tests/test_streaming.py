"""Check streaming semantics on CPU without a downloaded checkpoint."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from h3_causal import CausalVideoLatentResizer, load_model


def small_model():
    # Nonzero random temporal filters make lookahead and cache bugs observable.
    return CausalVideoLatentResizer(channels=32, embed_dim=32, blocks=4).eval()


class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.model = small_model()
        cls.x = torch.randn(2, 24, 12, 4, 5)

    def test_chunks_and_short_tail(self):
        # Use double precision to separate grouping errors from rounding
        # differences between convolution kernels for different batch sizes.
        model, x = small_model().double(), self.x.double()
        reference = model(x, chunk_size=None)
        self.assertEqual(reference.shape, (2, 24, 12, 8, 10))
        for size in (1, 5):
            actual = model(x, chunk_size=size)
            torch.testing.assert_close(reference, actual, atol=1e-10, rtol=1e-10)

    def test_changing_future_inside_a_chunk(self):
        original = self.model(self.x, chunk_size=5)
        for cut in (1, 4, 5, 8, 11):
            changed = self.x.clone()
            changed[:, :, cut:] *= -1
            y = self.model(changed, chunk_size=5)
            torch.testing.assert_close(y[:, :, :cut], original[:, :, :cut], rtol=0, atol=0)
            self.assertFalse(torch.equal(y[:, :, cut], original[:, :, cut]))

    def test_history_and_reset(self):
        state, outputs = None, []
        for x in self.x.split([1, 5, 3, 3], dim=2):
            y, state = self.model.forward_chunk(x, state)
            outputs.append(y)
            self.assertEqual(len(state.histories), 4)
            self.assertTrue(all(h.shape[2] == 4 for h in state.histories))
        torch.testing.assert_close(torch.cat(outputs, 2), self.model(self.x), atol=5e-5, rtol=1e-5)
        new = self.x[:, :, :1]
        fresh, _ = self.model.forward_chunk(new, None)
        self.assertTrue(torch.equal(fresh, outputs[0]))
        carried, _ = self.model.forward_chunk(new, state)
        self.assertFalse(torch.equal(fresh, carried))
        with self.assertRaises(ValueError):
            self.model.forward_chunk(new[:1], state)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.model(self.x[:, :3])
        with self.assertRaises(TypeError):
            self.model(self.x.int())
        with self.assertRaises(ValueError):
            self.model(self.x, chunk_size=0)

    def test_loader(self):
        from safetensors.torch import save_file

        weights = self.model.state_dict()
        with tempfile.TemporaryDirectory() as tmp, patch("h3_causal.CausalVideoLatentResizer", small_model):
            root = Path(tmp)
            save_file(weights, root / "model.safetensors")
            torch.save({"model": weights, "step": 100}, root / "export.pt")
            torch.save(weights, root / "raw.pt")
            for path in root.iterdir():
                model = load_model(path)
                self.assertFalse(model.training)
                self.assertTrue(torch.equal(model(self.x), self.model(self.x)))
            torch.save({"model": {"bogus": torch.ones(1)}}, root / "wrong.pt")
            with self.assertRaises(RuntimeError):
                load_model(root / "wrong.pt")


if __name__ == "__main__":
    unittest.main()

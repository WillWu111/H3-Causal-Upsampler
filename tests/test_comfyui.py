"""Exercise the custom node from a checkout without requiring a ComfyUI install."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

import h3_causal


class NestedTensor:
    def __init__(self, tensors):
        self.tensors = tensors


class ComfyNodeTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("H3-Causal-Upsampler", root / "__init__.py")
        package = importlib.util.module_from_spec(spec)
        mm = Mock()
        mm.get_torch_device.return_value = mm.intermediate_device.return_value = torch.device("cpu")
        self.paths = Mock()
        modules = {
            spec.name: package,
            spec.name + ".h3_causal": h3_causal,
            "folder_paths": self.paths,
            "comfy": SimpleNamespace(model_management=mm),
            "comfy.model_management": mm,
            "comfy.nested_tensor": SimpleNamespace(NestedTensor=NestedTensor),
            "comfy.utils": SimpleNamespace(ProgressBar=Mock()),
        }
        # Restore only our stubs so PyTorch's lazy imports remain registered.
        for name, module in modules.items():
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module
        spec.loader.exec_module(package)
        self.node = package.NODE_CLASS_MAPPINGS["H3CausalUpsampler"]()
        self.name = "H3-Causal-Upsampler/model.safetensors"
        self.paths.get_filename_list.return_value = ["a.safetensors", "other.pt", self.name]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "model.safetensors")
        self.paths.get_full_path_or_raise.return_value = self.path

    def test_choices_and_wrong_model(self):
        choices = self.node.INPUT_TYPES()["required"]["model_name"][0]
        self.assertEqual(choices, [self.name, "a.safetensors"])
        save_file({"wrong": torch.zeros(1)}, self.path)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.node.upscale({"samples": torch.ones(1, 24, 1, 2, 2)}, "a.safetensors", "5")

    def test_video_and_joint_audio(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = h3_causal.CausalVideoLatentResizer(channels=32, blocks=2, embed_dim=32).eval()
        save_file(model.state_dict(), self.path)
        x = torch.randn(1, 24, 7, 3, 4)
        audio = torch.randn(1, 32, 2, 37)
        joint = {"samples": NestedTensor((x, audio)), "noise_mask": torch.ones(1), "batch_index": [0]}
        with patch.object(h3_causal, "load_model", return_value=model):
            av, = self.node.upscale(joint, self.name, "5")
            video, = self.node.upscale({"samples": x}, self.name, "1")
        self.assertIs(av["samples"].tensors[1], audio)
        self.assertEqual(av["batch_index"], [0])
        self.assertNotIn("noise_mask", av)
        self.assertIn("noise_mask", joint)
        torch.testing.assert_close(av["samples"].tensors[0], model(x, chunk_size=5))
        torch.testing.assert_close(video["samples"], model(x, chunk_size=1))

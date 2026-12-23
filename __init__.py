"""ComfyUI custom node for H3-Causal-Upsampler."""

from contextlib import nullcontext

import torch


class H3CausalUpsampler:
    CATEGORY = "model/latent/minimax"
    DESCRIPTION = (
        "Upscale MiniMax H3 video latents by 2×. Joint H3 audio passes through unchanged. "
        "Use the H3-Causal-Upsampler weights from models/latent_upscale_models/."
    )
    FUNCTION = "upscale"
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        files = folder_paths.get_filename_list("latent_upscale_models")
        weights = [name for name in files if name.lower().endswith(".safetensors")]
        # The model directory is shared with other latent upscalers.
        weights.sort(key=lambda name: name.replace("\\", "/").lower() != "h3-causal-upsampler/model.safetensors")
        return {"required": {
            "samples": ("LATENT",),
            "model_name": (weights, {"tooltip": "Select H3-Causal-Upsampler/model.safetensors."}),
            "chunk_size": (["5", "1"], {"tooltip": "Use 5 for throughput or 1 for lower peak memory."}),
        }}

    @torch.inference_mode()
    def upscale(self, samples, model_name, chunk_size):
        import folder_paths
        import comfy.model_management as mm
        from comfy.nested_tensor import NestedTensor
        from comfy.utils import ProgressBar
        from safetensors import safe_open
        from .h3_causal import load_model

        latent = samples["samples"]
        joint = isinstance(latent, NestedTensor)
        video = latent.tensors[0] if joint else latent
        if (not isinstance(video, torch.Tensor) or video.ndim != 5 or video.shape[1] != 24
                or min(video.shape) < 1 or not video.is_floating_point()):
            raise ValueError("Expected a MiniMax H3 video latent [B,24,T,H,W] or an H3 video/audio pair.")
        if str(chunk_size) not in ("1", "5"):
            raise ValueError("chunk_size must be 1 or 5")
        if not model_name or not model_name.lower().endswith(".safetensors"):
            raise ValueError("Select H3-Causal-Upsampler/model.safetensors in models/latent_upscale_models/.")

        path = folder_paths.get_full_path_or_raise("latent_upscale_models", model_name)
        with safe_open(path, framework="pt", device="cpu") as weights:
            if not {"resizer.conv_in.weight", "temporal_blocks.0.dwconv.weight"}.issubset(weights.keys()):
                raise ValueError(f"{model_name} is incompatible. Select the H3-Causal-Upsampler weights.")
        model = load_model(path)
        device = mm.get_torch_device()
        if device.type != "cpu":
            mm.free_memory(mm.module_size(model) + mm.minimum_inference_memory(), device)
        model.to(device)
        bf16 = device.type in ("cuda", "npu") and mm.should_use_bf16(device)
        precision = torch.autocast(device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
        dtype = torch.bfloat16 if bf16 else torch.float32
        batch, channels, frames, height, width = video.shape
        output = video.new_empty((batch, channels, frames, height * 2, width * 2),
                                 device=mm.intermediate_device())
        progress = ProgressBar(frames)
        # Every execution starts a new clip. Cache only within this execution.
        state = None
        offset = 0
        with precision:
            for chunk in video.split(int(chunk_size), dim=2):
                mm.throw_exception_if_processing_interrupted()
                x = chunk.to(device=device, dtype=dtype).contiguous()
                y, state = model.forward_chunk(x, state)
                end = offset + y.shape[2]
                output[:, :, offset:end].copy_(y)
                progress.update_absolute(end)
                offset = end

        result = samples.copy()
        result["samples"] = NestedTensor((output, latent.tensors[1])) if joint else output
        result.pop("noise_mask", None)  # The original mask has the old spatial size.
        return (result,)


NODE_CLASS_MAPPINGS = {"H3CausalUpsampler": H3CausalUpsampler}
NODE_DISPLAY_NAME_MAPPINGS = {"H3CausalUpsampler": "H3 Causal Upsampler (2x)"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

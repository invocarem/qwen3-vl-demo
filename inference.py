"""Load Qwen3-VL and run image grounding inference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

# Reduces CUDA fragmentation when loading repeatedly beside other GPU clients (e.g. vLLM).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
QuantizationMode = Literal["none", "8bit", "4bit"]


def _parse_memory_limit(value: str) -> int | str:
    """Return a GiB string for accelerate or an integer byte count."""
    value = value.strip()
    if value.isdigit():
        return int(value)
    return value


def _cuda_free_gib() -> float | None:
    if not torch.cuda.is_available():
        return None
    free_bytes, _total = torch.cuda.mem_get_info(0)
    return free_bytes / (1024**3)


def _warn_if_tight_vram(max_gpu_memory: str | None, quantization: QuantizationMode) -> None:
    free_gib = _cuda_free_gib()
    if free_gib is None:
        return

    print(f"CUDA device 0 free memory: {free_gib:.1f} GiB")
    if quantization == "none" and free_gib < 10.0:
        print(
            "Warning: BF16 Qwen3-VL-4B typically needs ~9–12 GiB on GPU. "
            "With another model loaded (e.g. vLLM), use --quantize 4bit and/or --max-gpu-memory."
        )
    if max_gpu_memory is None and free_gib < 12.0 and quantization == "none":
        print(
            "Tip: pass --max-gpu-memory 9GiB to cap GPU use and offload overflow to CPU "
            "(works on DGX Spark unified memory)."
        )


def _build_quantization_config(mode: QuantizationMode) -> BitsAndBytesConfig | None:
    if mode == "none":
        return None
    if mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def _build_load_kwargs(
    *,
    quantization: QuantizationMode,
    max_gpu_memory: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    quant_config = _build_quantization_config(quantization)
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
    else:
        kwargs["dtype"] = "auto"

    if max_gpu_memory is not None:
        # Leave headroom on CPU/unified memory for vision activations and KV cache.
        kwargs["max_memory"] = {
            0: _parse_memory_limit(max_gpu_memory),
            "cpu": "48GiB",
        }
    return kwargs


@dataclass
class Qwen3VLRunner:
    model_id: str = DEFAULT_MODEL_ID
    max_new_tokens: int = 1024
    quantization: QuantizationMode = "none"
    max_gpu_memory: str | None = None

    def __post_init__(self) -> None:
        _warn_if_tight_vram(self.max_gpu_memory, self.quantization)
        load_kwargs = _build_load_kwargs(
            quantization=self.quantization,
            max_gpu_memory=self.max_gpu_memory,
        )

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            **load_kwargs,
        )
        self.model.eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def generate(self, messages: list[dict[str, Any]]) -> str:
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(
            messages,
            image_patch_size=16,
        )

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            do_resize=False,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids, strict=True)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0]


def load_image_size(image_path: str | Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return width, height

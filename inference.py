"""Load Qwen3-VL and run image grounding inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"


@dataclass
class Qwen3VLRunner:
    model_id: str = DEFAULT_MODEL_ID
    max_new_tokens: int = 1024

    def __post_init__(self) -> None:
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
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

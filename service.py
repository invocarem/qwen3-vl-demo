"""Shared grounding logic for CLI and HTTP server."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from grounding import DEFAULT_USER_PROMPT, build_messages, parse_detections
from inference import DEFAULT_MODEL_ID, Qwen3VLRunner, load_image_size

QuantizationMode = Literal["none", "8bit", "4bit"]


@dataclass
class GroundingConfig:
    model_id: str = DEFAULT_MODEL_ID
    max_new_tokens: int = 512
    quantization: QuantizationMode = "none"
    max_gpu_memory: str | None = None
    max_pixels: int | None = None

    @classmethod
    def from_env(cls) -> GroundingConfig:
        quant = os.environ.get("QWEN_QUANTIZE", "none").lower()
        if quant not in ("none", "8bit", "4bit"):
            raise ValueError(f"Invalid QWEN_QUANTIZE: {quant!r}")

        max_pixels_raw = os.environ.get("QWEN_MAX_PIXELS")
        max_pixels = int(max_pixels_raw) if max_pixels_raw else None

        return cls(
            model_id=os.environ.get("QWEN_MODEL_ID", DEFAULT_MODEL_ID),
            max_new_tokens=int(os.environ.get("QWEN_MAX_NEW_TOKENS", "512")),
            quantization=quant,  # type: ignore[arg-type]
            max_gpu_memory=os.environ.get("QWEN_MAX_GPU_MEMORY"),
            max_pixels=max_pixels,
        )


class GroundingService:
    def __init__(self, config: GroundingConfig) -> None:
        self.config = config
        self._runner: Qwen3VLRunner | None = None

    @property
    def ready(self) -> bool:
        return self._runner is not None

    def load(self) -> None:
        if self._runner is not None:
            return
        print(f"Loading model: {self.config.model_id}")
        self._runner = Qwen3VLRunner(
            model_id=self.config.model_id,
            max_new_tokens=self.config.max_new_tokens,
            quantization=self.config.quantization,
            max_gpu_memory=self.config.max_gpu_memory,
        )
        print("Model ready.")

    def run(
        self,
        image_path: Path,
        *,
        prompt: str = DEFAULT_USER_PROMPT,
        max_pixels: int | None = None,
        raw: bool = False,
    ) -> dict[str, Any]:
        if self._runner is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        image_path = image_path.expanduser().resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        pixels = max_pixels if max_pixels is not None else self.config.max_pixels
        messages = build_messages(
            str(image_path),
            user_prompt=prompt,
            max_pixels=pixels,
        )
        output_text = self._runner.generate(messages)

        if raw:
            return {
                "image": str(image_path),
                "model_output": output_text,
            }

        image_width, image_height = load_image_size(image_path)
        detections = parse_detections(
            output_text,
            image_width=image_width,
            image_height=image_height,
        )
        return {
            "image": str(image_path),
            "image_size": {"width": image_width, "height": image_height},
            "model_output": output_text,
            "detections": [
                {
                    "label": d.label,
                    "bbox_2d": list(d.bbox_2d),
                    "bbox_pixels": list(d.bbox_pixels),
                    "center_pixels": [
                        round(d.center_pixels[0], 1),
                        round(d.center_pixels[1], 1),
                    ],
                }
                for d in detections
            ],
        }

    def run_upload(
        self,
        image_bytes: bytes,
        filename: str,
        *,
        prompt: str = DEFAULT_USER_PROMPT,
        max_pixels: int | None = None,
        raw: bool = False,
    ) -> dict[str, Any]:
        suffix = Path(filename).suffix or ".png"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = Path(tmp.name)
        try:
            return self.run(
                tmp_path,
                prompt=prompt,
                max_pixels=max_pixels,
                raw=raw,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

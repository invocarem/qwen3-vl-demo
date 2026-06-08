"""Phase 1 CLI: Qwen3-VL button grounding with Transformers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounding import DEFAULT_USER_PROMPT
from service import GroundingConfig, GroundingService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect UI elements in a screenshot with Qwen3-VL (Transformers)."
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to a local screenshot or UI image.",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_USER_PROMPT,
        help="Grounding instruction sent to the model.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model id. Weights download automatically on first run.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate (lower uses less memory).",
    )
    parser.add_argument(
        "--quantize",
        choices=("none", "8bit", "4bit"),
        default="none",
        help="Weight quantization. Use 4bit when vLLM or another model already uses GPU memory.",
    )
    parser.add_argument(
        "--max-gpu-memory",
        default=None,
        metavar="SIZE",
        help='Cap GPU memory for loading (e.g. "9GiB"). Overflow goes to CPU/unified memory.',
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=None,
        help="Resize large images to at most this many pixels (e.g. 1048576 for 1024x1024).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Print the raw model text without parsing detections.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")

    config = GroundingConfig.from_env()
    if args.model is not None:
        config.model_id = args.model
    config.max_new_tokens = args.max_new_tokens
    config.quantization = args.quantize
    config.max_gpu_memory = args.max_gpu_memory
    if args.max_pixels is not None:
        config.max_pixels = args.max_pixels

    print(f"Loading model: {config.model_id}")
    print("Note: first run downloads weights from Hugging Face into the local cache.")
    service = GroundingService(config)
    service.load()

    print(f"Running grounding on: {image_path}")
    result = service.run(
        image_path,
        prompt=args.prompt,
        max_pixels=args.max_pixels,
        raw=args.raw,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

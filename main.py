"""Phase 1 CLI: Qwen3-VL button grounding with Transformers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounding import DEFAULT_USER_PROMPT, build_messages, parse_detections
from inference import DEFAULT_MODEL_ID, Qwen3VLRunner, load_image_size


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
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id. Weights download automatically on first run.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum tokens to generate.",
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

    print(f"Loading model: {args.model}")
    print("Note: first run downloads weights from Hugging Face into the local cache.")
    runner = Qwen3VLRunner(
        model_id=args.model,
        max_new_tokens=args.max_new_tokens,
    )

    messages = build_messages(str(image_path), user_prompt=args.prompt)
    print(f"Running grounding on: {image_path}")
    output_text = runner.generate(messages)

    if args.raw:
        print(output_text)
        return

    image_width, image_height = load_image_size(image_path)
    detections = parse_detections(
        output_text,
        image_width=image_width,
        image_height=image_height,
    )

    result = {
        "image": str(image_path),
        "image_size": {"width": image_width, "height": image_height},
        "model_output": output_text,
        "detections": [
            {
                "label": detection.label,
                "bbox_2d": list(detection.bbox_2d),
                "bbox_pixels": list(detection.bbox_pixels),
                "center_pixels": [
                    round(detection.center_pixels[0], 1),
                    round(detection.center_pixels[1], 1),
                ],
            }
            for detection in detections
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

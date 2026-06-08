"""Parse Qwen3-VL grounding output and convert normalized boxes to pixels."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


GROUNDING_SYSTEM_PROMPT = (
    "You are a helpful assistant for detecting UI elements in screenshots. "
    "When asked to locate elements, return only a JSON array. "
    "Each item must have 'label' (string) and 'bbox_2d' ([xmin, ymin, xmax, ymax]) "
    "with coordinates scaled between 0 and 1000, where (0, 0) is the top-left corner "
    "and (1000, 1000) is the bottom-right corner."
)

DEFAULT_USER_PROMPT = (
    "Detect all clickable buttons in this screenshot. "
    "Return a JSON array with 'label' and 'bbox_2d' for each button."
)


@dataclass(frozen=True)
class Detection:
    label: str
    bbox_2d: tuple[int, int, int, int]
    bbox_pixels: tuple[int, int, int, int]
    center_pixels: tuple[float, float]


def build_messages(
    image_path: str,
    *,
    user_prompt: str = DEFAULT_USER_PROMPT,
    system_prompt: str = GROUNDING_SYSTEM_PROMPT,
    max_pixels: int | None = None,
) -> list[dict[str, Any]]:
    image_content: dict[str, Any] = {"type": "image", "image": image_path}
    if max_pixels is not None:
        image_content["max_pixels"] = max_pixels

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                image_content,
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def _extract_json_payload(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("Model returned empty text.")

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError(f"Could not parse JSON from model output:\n{text}") from None


def _normalize_bbox(raw_bbox: Any) -> tuple[int, int, int, int]:
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        raise ValueError(f"Expected bbox_2d with 4 values, got: {raw_bbox!r}")

    xmin, ymin, xmax, ymax = (int(round(float(v))) for v in raw_bbox)
    xmin = max(0, min(1000, xmin))
    ymin = max(0, min(1000, ymin))
    xmax = max(0, min(1000, xmax))
    ymax = max(0, min(1000, ymax))
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"Invalid bbox_2d after normalization: {(xmin, ymin, xmax, ymax)}")
    return xmin, ymin, xmax, ymax


def bbox_to_pixels(
    bbox_2d: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = bbox_2d
    x1 = int(round(xmin / 1000 * image_width))
    y1 = int(round(ymin / 1000 * image_height))
    x2 = int(round(xmax / 1000 * image_width))
    y2 = int(round(ymax / 1000 * image_height))

    x1 = max(0, min(image_width - 1, x1))
    y1 = max(0, min(image_height - 1, y1))
    x2 = max(0, min(image_width, x2))
    y2 = max(0, min(image_height, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid pixel bbox for {image_width}x{image_height}: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def parse_detections(
    model_output: str,
    *,
    image_width: int,
    image_height: int,
) -> list[Detection]:
    payload = _extract_json_payload(model_output)
    if isinstance(payload, dict):
        items = payload.get("detections") or payload.get("objects") or payload.get("results")
        if items is None:
            raise ValueError(
                "Expected a JSON array or an object with 'detections'/'objects'/'results'."
            )
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError(f"Unexpected JSON type: {type(payload).__name__}")

    detections: list[Detection] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"Each detection must be an object, got: {item!r}")

        label = str(item.get("label") or item.get("name") or item.get("text") or "unknown")
        raw_bbox = item.get("bbox_2d") or item.get("bbox") or item.get("box")
        bbox_2d = _normalize_bbox(raw_bbox)
        bbox_pixels = bbox_to_pixels(bbox_2d, image_width, image_height)
        center_pixels = (
            (bbox_pixels[0] + bbox_pixels[2]) / 2,
            (bbox_pixels[1] + bbox_pixels[3]) / 2,
        )
        detections.append(
            Detection(
                label=label,
                bbox_2d=bbox_2d,
                bbox_pixels=bbox_pixels,
                center_pixels=center_pixels,
            )
        )

    return detections

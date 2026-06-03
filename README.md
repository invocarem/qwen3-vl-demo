# qwen3-vl-demo

Phase 1 demo for running [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) with Hugging Face Transformers. Given a screenshot, the model detects UI elements (for example buttons) and returns bounding boxes you can use for clicking or highlighting.

This project uses **Transformers only**. vLLM and SGLang are not required for this phase.

## What it does

1. Loads Qwen3-VL locally via Transformers
2. Sends a screenshot plus a grounding prompt
3. Parses the model's JSON output
4. Converts normalized coordinates (0–1000) to pixel coordinates

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) for dependency management
- NVIDIA GPU recommended (~10–12 GB VRAM for the 4B BF16 model)
- Network access on first run (model weights are downloaded automatically)

## Setup

```bash
git clone <your-repo-url>
cd qwen3-vl-demo

uv sync
```

## Model download

You do **not** need to manually download the model. The first run of `from_pretrained("Qwen/Qwen3-VL-4B-Instruct")` downloads weights from Hugging Face into your local cache (typically `~/.cache/huggingface/hub/`, about 8.9 GB).

To prefetch the model:

```bash
uv run huggingface-cli download Qwen/Qwen3-VL-4B-Instruct
```

If you hit rate limits, log in first:

```bash
uv run huggingface-cli login
```

## Usage

Detect all buttons in a screenshot:

```bash
uv run python main.py --image /path/to/screenshot.png
```

Find a specific element:

```bash
uv run python main.py \
  --image /path/to/screenshot.png \
  --prompt 'Find the "Submit" button. Return JSON with label and bbox_2d scaled 0-1000.'
```

Print raw model output without JSON parsing:

```bash
uv run python main.py --image /path/to/screenshot.png --raw
```

Use a different model id:

```bash
uv run python main.py \
  --image /path/to/screenshot.png \
  --model Qwen/Qwen3-VL-4B-Instruct
```

## Output

Example result:

```json
{
  "image": "/path/to/screenshot.png",
  "image_size": { "width": 1920, "height": 1080 },
  "detections": [
    {
      "label": "Submit",
      "bbox_2d": [120, 450, 380, 520],
      "bbox_pixels": [230, 486, 730, 562],
      "center_pixels": [480.0, 524.0]
    }
  ]
}
```

| Field | Description |
|-------|-------------|
| `bbox_2d` | Model output on a 0–1000 scale, `(0,0)` top-left |
| `bbox_pixels` | `[x1, y1, x2, y2]` in actual image pixels |
| `center_pixels` | Suggested click point |

## Project layout

```
qwen3-vl-demo/
├── main.py        # CLI entry point
├── inference.py   # Model loading and generation
├── grounding.py   # Prompts, JSON parsing, coordinate conversion
└── pyproject.toml
```

## How coordinates work

Qwen3-VL returns boxes on a normalized 0–1000 grid. This project converts them to pixels:

```
x_pixel = bbox_2d_x / 1000 * image_width
y_pixel = bbox_2d_y / 1000 * image_height
```

Use `bbox_pixels` or `center_pixels` directly for automation.

## Next steps (Phase 2)

When you need a production API, higher throughput, or concurrent requests, consider moving to vLLM or SGLang. For local scripts and prototyping, Transformers is enough.

## References

- [Qwen3-VL-4B-Instruct on Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- [Qwen3-VL GitHub](https://github.com/QwenLM/Qwen3-VL)

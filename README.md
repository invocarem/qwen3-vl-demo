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
- NVIDIA GPU recommended (~10–12 GB VRAM for the 4B BF16 model; ~4–6 GB with 4-bit quantization)
- Network access on first run (model weights are downloaded automatically)

On **DGX Spark** (GB10, 128 GB unified memory), treat “VRAM” and system RAM as one pool. If another service (for example vLLM running DeepSeek) already uses ~10 GB on the GPU, a second full BF16 model will not fit — use the memory options below or run Qwen on your other Spark node.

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

### Low memory / sharing the GPU with vLLM

If DeepSeek (or any vLLM server) is already on the GPU, cap Qwen’s footprint:

```bash
# Recommended when ~10 GB is already used by vLLM on the same machine
uv run python main.py \
  --image /path/to/screenshot.png \
  --quantize 4bit \
  --max-gpu-memory 9GiB \
  --max-pixels 1048576 \
  --max-new-tokens 512
```

| Flag | Effect |
|------|--------|
| `--quantize 4bit` | ~4–6 GB weights instead of ~9 GB BF16 |
| `--max-gpu-memory 9GiB` | Limits GPU layers; rest on CPU/unified memory |
| `--max-pixels 1048576` | Caps vision tokens (~1024×1024); fine for UI screenshots |
| `--max-new-tokens 512` | Smaller KV cache during generation |

Check free GPU memory before a run:

```bash
nvidia-smi
```

If a previous run was killed (exit code 143) or hung during “Loading weights”, ensure no stale `python` process is holding memory, and that system `available` RAM is not near zero (`free -h`).

### Two DGX Sparks with tensor-parallel vLLM

If DeepSeek (or similar) runs with **tensor parallelism** across both nodes, each Spark holds one vLLM worker (`VLLM::Worker_TP0` on spark1, `VLLM::Worker_TP1` on spark2). Each worker typically reserves ~10 GB on its local GPU, so **neither machine has a spare GPU for a second full model**.

In that setup, run Qwen on **one** Spark (spark1 is fine) with the low-memory flags above — do not expect spark2 to be freer.

Optional: lower vLLM’s `--gpu-memory-utilization` (for example `0.45`) on **both** workers if you need more headroom for Qwen on the node where you run this CLI.

## Production HTTP server

The server loads the model **once** at startup and handles requests without reloading weights.

```bash
# Recommended on spark1 beside vLLM
export QWEN_QUANTIZE=4bit
export QWEN_MAX_GPU_MEMORY=9GiB
export QWEN_MAX_PIXELS=1048576
export QWEN_MAX_NEW_TOKENS=512
export QWEN_HOST=0.0.0.0
export QWEN_PORT=8080

uv sync
uv run qwen3-vl-server
# or: uv run python server.py
```

| Variable | Default | Description |
|----------|---------|-------------|
| `QWEN_MODEL_ID` | `Qwen/Qwen3-VL-4B-Instruct` | Hugging Face model id |
| `QWEN_QUANTIZE` | `none` | `none`, `8bit`, or `4bit` |
| `QWEN_MAX_GPU_MEMORY` | (unset) | e.g. `9GiB` |
| `QWEN_MAX_PIXELS` | (unset) | e.g. `1048576` |
| `QWEN_MAX_NEW_TOKENS` | `512` | Generation limit |
| `QWEN_MAX_CONCURRENT` | `1` | Parallel inferences (keep `1` if memory is tight) |
| `QWEN_HOST` | `127.0.0.1` | Bind address |
| `QWEN_PORT` | `8080` | Listen port |

### Endpoints

- `GET /health` — readiness and model id
- `POST /v1/ground` — multipart upload (`image` file, optional `prompt`, `max_pixels`, `raw`)
- `POST /v1/ground/path` — JSON body with `image_path` on the server host

Example upload:

```bash
curl -s -X POST http://127.0.0.1:8080/v1/ground \
  -F "image=@/path/to/screenshot.png" \
  -F 'prompt=Detect all clickable buttons. Return JSON with label and bbox_2d.' \
  | jq .
```

Example local path (server must read the file):

```bash
curl -s -X POST http://127.0.0.1:8080/v1/ground/path \
  -H 'Content-Type: application/json' \
  -d '{"image_path": "/path/to/screenshot.png"}' \
  | jq .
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
├── server.py      # FastAPI production server
├── service.py     # Shared grounding logic (CLI + server)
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

When you need higher throughput or many concurrent clients, add a dedicated vLLM instance for `Qwen/Qwen3-VL-4B-Instruct-FP8`. The HTTP server above is enough for internal production with modest QPS.

## References

- [Qwen3-VL-4B-Instruct on Hugging Face](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- [Qwen3-VL GitHub](https://github.com/QwenLM/Qwen3-VL)

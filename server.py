"""Production HTTP API: load Qwen3-VL once, serve grounding requests."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from grounding import DEFAULT_USER_PROMPT
from service import GroundingConfig, GroundingService

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080


def _max_concurrent() -> int:
    return max(1, int(os.environ.get("QWEN_MAX_CONCURRENT", "1")))


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = GroundingConfig.from_env()
    service = GroundingService(config)
    # Load synchronously at startup so first request is fast.
    await asyncio.to_thread(service.load)
    app.state.service = service
    app.state.semaphore = asyncio.Semaphore(_max_concurrent())
    yield


app = FastAPI(
    title="Qwen3-VL Grounding API",
    version="0.1.0",
    lifespan=lifespan,
)


class GroundPathRequest(BaseModel):
    image_path: str = Field(..., description="Absolute or ~ path readable on this host.")
    prompt: str = DEFAULT_USER_PROMPT
    max_pixels: int | None = None
    raw: bool = False


@app.get("/health")
async def health() -> dict[str, Any]:
    service: GroundingService = app.state.service
    return {"status": "ok" if service.ready else "loading", "model": service.config.model_id}


@app.post("/v1/ground")
async def ground_upload(
    image: Annotated[UploadFile, File(...)],
    prompt: Annotated[str, Form()] = DEFAULT_USER_PROMPT,
    max_pixels: Annotated[int | None, Form()] = None,
    raw: Annotated[bool, Form()] = False,
) -> dict[str, Any]:
    """Upload a screenshot; returns detections as JSON."""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Expected an image file.")

    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    return await _run_inference(
        lambda svc: svc.run_upload(
            data,
            image.filename or "upload.png",
            prompt=prompt,
            max_pixels=max_pixels,
            raw=raw,
        )
    )


@app.post("/v1/ground/path")
async def ground_path(body: GroundPathRequest) -> dict[str, Any]:
    """Ground an image already on disk (same machine as the server)."""
    return await _run_inference(
        lambda svc: svc.run(
            Path(body.image_path),
            prompt=body.prompt,
            max_pixels=body.max_pixels,
            raw=body.raw,
        )
    )


async def _run_inference(fn) -> dict[str, Any]:
    service: GroundingService = app.state.service
    semaphore: asyncio.Semaphore = app.state.semaphore

    async with semaphore:
        try:
            return await asyncio.to_thread(fn, service)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc


def main() -> None:
    import uvicorn

    host = os.environ.get("QWEN_HOST", DEFAULT_HOST)
    port = int(os.environ.get("QWEN_PORT", str(DEFAULT_PORT)))
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        log_level=os.environ.get("QWEN_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()

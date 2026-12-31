import os
import re
import uuid
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Sapna AI Video Studio", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

class StoryRequest(BaseModel):
    story: str = Field(min_length=20, max_length=30000)
    scene_seconds: int = Field(default=60, ge=60, le=60)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=5000)
    seconds: int = Field(default=10, ge=2, le=60)

def split_story(text: str, seconds: int = 60):
    clean = re.sub(r"\s+", " ", text).strip()
    # Keep paragraphs/sentences intact where possible, then pack into one-minute blocks.
    chunks = re.split(r"(?<=[.!?।])\s+", clean)
    scenes, current = [], []
    # Approximate narration capacity at 130 words/minute.
    limit = 130
    count = 0
    for sentence in chunks:
        words = sentence.split()
        if current and count + len(words) > limit:
            scenes.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += len(words)
    if current:
        scenes.append(" ".join(current))
    return [
        {"scene": i + 1, "start_seconds": i * seconds, "end_seconds": (i + 1) * seconds,
         "duration_seconds": seconds, "story": value}
        for i, value in enumerate(scenes)
    ]

@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/healthz")
async def health():
    return {"status": "ok", "app": "Sapna AI Video Studio"}

@app.post("/api/split-story")
async def split_story_api(req: StoryRequest):
    scenes = split_story(req.story, req.scene_seconds)
    return {"scene_count": len(scenes), "scene_seconds": req.scene_seconds, "scenes": scenes}

@app.post("/api/generate")
async def generate(req: GenerateRequest):
    endpoint = os.getenv("COMFYUI_URL", "").rstrip("/")
    if not endpoint:
        raise HTTPException(
            status_code=503,
            detail="Video generation is not connected yet. Add a GPU inference endpoint (for example, a self-hosted ComfyUI server) as COMFYUI_URL. Render hosts the app; it does not provide the GPU needed for large video models."
        )
    # Generic ComfyUI prompt submission. A model-specific workflow must be installed on that GPU server.
    payload = {"prompt": {"client_id": str(uuid.uuid4()), "prompt": {"1": {
        "class_type": "CLIPTextEncode", "inputs": {"text": req.prompt, "clip": ["2", 0]}
    }}}}
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            response = await client.post(f"{endpoint}/prompt", json=payload["prompt"])
            response.raise_for_status()
            return {"status": "submitted", "provider": "ComfyUI", "result": response.json()}
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"GPU generation endpoint error: {exc}") from exc

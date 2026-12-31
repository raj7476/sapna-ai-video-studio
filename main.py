import os
import re
import uuid
import subprocess
import tempfile
from pathlib import Path
from typing import List

import httpx
import imageio_ffmpeg
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import BackgroundTasks
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).parent
STATIC_DIR = APP_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
OUTPUT_DIR = Path(tempfile.gettempdir()) / "sapna-video-studio"
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Sapna AI Video Studio", version="0.2.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

class StoryRequest(BaseModel):
    story: str = Field(min_length=20, max_length=30000)
    scene_seconds: int = Field(default=60, ge=60, le=60)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=10, max_length=5000)
    seconds: int = Field(default=10, ge=2, le=60)

def split_story(text: str, seconds: int = 60):
    clean = re.sub(r"\\s+", " ", text).strip()
    chunks = re.split(r"(?<=[.!?।])\\s+", clean)
    scenes, current, count = [], [], 0
    limit = 130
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

def scene_prompt(scene):
    return (
        "Create a cinematic, photorealistic horror video for this scene. "
        "Keep character faces, clothing, locations and lighting consistent with previous scenes. "
        "Use suspenseful camera movement, realistic acting, detailed environment and natural sound design. "
        "Avoid subtitles, captions, logos and watermarks. Scene story: " + scene
    )

def remove_file(path: str):
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:
        pass

@app.get("/")
async def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/healthz")
async def health():
    return {"status": "ok", "app": "Sapna AI Video Studio"}

@app.post("/api/split-story")
async def split_story_api(req: StoryRequest):
    scenes = split_story(req.story, req.scene_seconds)
    return {
        "scene_count": len(scenes), "scene_seconds": req.scene_seconds,
        "scenes": [{**s, "video_prompt": scene_prompt(s["story"])} for s in scenes]
    }

@app.post("/api/generate")
async def generate(req: GenerateRequest):
    endpoint = os.getenv("COMFYUI_URL", "").rstrip("/")
    if not endpoint:
        raise HTTPException(
            status_code=503,
            detail="AI video engine is not connected. Render hosts this website but has no video-generation GPU. Connect a GPU server running a compatible ComfyUI video workflow using COMFYUI_URL before generation can run."
        )
    raise HTTPException(
        status_code=501,
        detail="GPU endpoint detected, but a model-specific ComfyUI workflow must be configured before generation can run safely."
    )

@app.post("/api/assemble")
async def assemble(background_tasks: BackgroundTasks, clips: List[UploadFile] = File(...)):
    if not clips:
        raise HTTPException(status_code=400, detail="Upload at least one video clip.")
    if len(clips) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 clips per video.")
    job_dir = OUTPUT_DIR / str(uuid.uuid4())
    job_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    try:
        for index, clip in enumerate(clips, start=1):
            suffix = Path(clip.filename or "").suffix.lower()
            if suffix not in {".mp4", ".mov", ".m4v", ".webm"}:
                raise HTTPException(status_code=400, detail=f"Unsupported clip format: {suffix or 'unknown'}")
            target = job_dir / f"clip_{index:03d}{suffix}"
            size = 0
            with target.open("wb") as out:
                while True:
                    chunk = await clip.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > 150 * 1024 * 1024:
                        raise HTTPException(status_code=413, detail="Each clip must be 150 MB or smaller.")
                    out.write(chunk)
            saved.append(target)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        listing = job_dir / "clips.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\\n" for p in saved), encoding="utf-8")
        output = job_dir / "sapna_final_video.mp4"
        command = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                   "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-movflags", "+faststart", str(output)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=900)
        if result.returncode != 0 or not output.exists():
            raise HTTPException(status_code=500, detail="Could not merge clips. Please use compatible MP4/MOV clips with standard video and audio codecs.")
        background_tasks.add_task(lambda: None)
        return FileResponse(output, media_type="video/mp4", filename="sapna_final_video.mp4",
                            background=BackgroundTasks())
    except HTTPException:
        raise
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Video merging took too long. Try fewer or shorter clips.")
    finally:
        for clip in clips:
            await clip.close()

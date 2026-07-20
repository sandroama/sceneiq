"""FastAPI service entrypoint.

Run locally:
    make api
    # or: uvicorn sceneiq.api.main:app --reload

OpenAPI docs: http://localhost:8000/docs

Phase 1-5 endpoints:
    GET  /health
    POST /v1/upload      multipart video → builds a ScenePipeline, returns a video_id
    GET  /v1/ask         video_id + question → grounded answer + evidence frames
    GET  /v1/scene/{id}  full scene summary (tracks + events) for a video_id

State is in-memory and not persistent across restarts. Phase 6 will persist
processed scenes to disk so the demo survives Spaces hibernation.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from sceneiq import __version__
from sceneiq.perception.detection_grounding import MockGroundingDetector
from sceneiq.reasoning.pipeline import ScenePipeline, build_pipeline_from_video

app = FastAPI(
    title="sceneiq",
    description="Video Scene Understanding Agent (Project G)",
    version=__version__,
)

# In-memory store of processed scenes
_SCENES: dict[str, ScenePipeline] = {}


class HealthResponse(BaseModel):
    status: str
    version: str
    n_scenes: int


class UploadResponse(BaseModel):
    video_id: str
    n_frames: int
    n_tracks: int
    n_events: int


class AskResponse(BaseModel):
    video_id: str
    question: str
    answer: str
    confidence: float
    evidence: list[dict[str, Any]]


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        n_scenes=len(_SCENES),
    )


@app.post("/v1/upload", response_model=UploadResponse, tags=["video"])
async def upload_video(
    file: UploadFile = File(...),  # noqa: B008 — idiomatic FastAPI dependency default
    stride: int = 10,
    max_frames: int = 60,
) -> UploadResponse:
    """Upload a video, run perception + tracking, register the scene."""
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
    try:
        with tmp.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        video_id = uuid.uuid4().hex[:12]
        try:
            pipeline = build_pipeline_from_video(
                tmp,
                detector=MockGroundingDetector(),  # CPU-friendly default
                stride=stride,
                max_frames=max_frames,
            )
        except Exception as exc:  # pragma: no cover  — boundary
            raise HTTPException(status_code=500, detail=f"video processing failed: {exc}") from exc
        _SCENES[video_id] = pipeline
        return UploadResponse(
            video_id=video_id,
            n_frames=len(pipeline.frames),
            n_tracks=len(pipeline.trajectories),
            n_events=len(pipeline.events),
        )
    finally:
        try:
            tmp.unlink()
        except OSError:  # pragma: no cover
            pass


@app.get("/v1/ask", response_model=AskResponse, tags=["qa"])
def ask(video_id: str, question: str) -> AskResponse:
    """Ask a grounded question about an uploaded video."""
    pipeline = _SCENES.get(video_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail=f"unknown video_id: {video_id}")
    grounded = pipeline.ask(question)
    return AskResponse(
        video_id=video_id,
        question=question,
        answer=grounded.answer,
        confidence=grounded.confidence,
        evidence=[e.__dict__ for e in grounded.evidence],
    )


@app.get("/v1/scene/{video_id}", tags=["video"])
def scene_summary(video_id: str) -> dict[str, Any]:
    pipeline = _SCENES.get(video_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail=f"unknown video_id: {video_id}")
    return pipeline.summary()

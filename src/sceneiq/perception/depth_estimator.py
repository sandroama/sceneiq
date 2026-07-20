"""Depth estimator wrapper (Phase 4).

Common interface ``DepthEstimator`` with two backends:

  * ``HeuristicDepthEstimator``  — synthesizes a depth map from bbox area
                                    (smaller ⇒ farther). Deterministic, no
                                    weights. Used for tests + offline smoke.
  * ``DepthAnythingV2Estimator``  — real Depth Anything v2 via Hugging Face.
                                    ~150 MB for the small variant; CPU-runnable
                                    at ~3-5s per frame.

The reasoning layer doesn't care which backend produced the map — it only
uses a per-detection scalar (``mean_depth``) to answer "behind/in front of"
questions.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.schemas import Detection


@dataclass
class DepthForDetection:
    detection: Detection
    mean_depth: float       # higher = farther; backend-specific units


class DepthEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: Frame) -> np.ndarray:
        """Return a depth map of shape (H, W). Larger = farther."""

    def per_detection(
        self, frame: Frame, detections: list[Detection]
    ) -> list[DepthForDetection]:
        if not detections:
            return []
        depth = self.estimate(frame)
        out: list[DepthForDetection] = []
        h, w = depth.shape[:2]
        for d in detections:
            x1 = max(0, min(w, d.bbox.x1))
            x2 = max(0, min(w, d.bbox.x2))
            y1 = max(0, min(h, d.bbox.y1))
            y2 = max(0, min(h, d.bbox.y2))
            roi = depth[y1:y2, x1:x2]
            mean = float(roi.mean()) if roi.size else 0.0
            out.append(DepthForDetection(detection=d, mean_depth=mean))
        return out


class HeuristicDepthEstimator(DepthEstimator):
    """Synthetic depth map: a smooth gradient from top (far) to bottom (near).

    Good enough for tests + dashboard mock-ups; *not* useful for real spatial
    reasoning. Use ``DepthAnythingV2Estimator`` for actual eval runs.
    """

    def estimate(self, frame: Frame) -> np.ndarray:
        if frame.bgr is None:
            return np.zeros((1, 1), dtype=np.float32)
        h, w = frame.bgr.shape[:2]
        # gradient: top row = 1.0 (far), bottom row = 0.0 (near)
        column = np.linspace(1.0, 0.0, h, dtype=np.float32)
        depth = np.tile(column.reshape(h, 1), (1, w))
        return depth


class DepthAnythingV2Estimator(DepthEstimator):
    """Real Depth Anything v2 via Hugging Face. CPU-runnable but slow."""

    def __init__(
        self,
        model: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "cpu",
    ):
        self._model_name = model
        self._device = device
        self._pipeline: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "transformers is required for DepthAnythingV2Estimator."
            ) from e
        self._pipeline = pipeline(
            task="depth-estimation",
            model=self._model_name,
            device=-1 if self._device == "cpu" else self._device,
        )

    def estimate(self, frame: Frame) -> np.ndarray:
        if frame.bgr is None:
            return np.zeros((1, 1), dtype=np.float32)
        self._ensure_loaded()
        assert self._pipeline is not None

        # Hugging Face's depth pipeline expects PIL.Image
        from PIL import Image

        rgb = frame.bgr[..., ::-1]
        pil = Image.fromarray(rgb)
        result = self._pipeline(pil)
        depth = np.array(result["depth"], dtype=np.float32)
        return depth


def get_depth_estimator(name: str | None = None) -> DepthEstimator:
    """Factory used by the API + smoke. Defaults to heuristic for offline runs."""
    name = (name or os.getenv("SCENEIQ_DEPTH", "heuristic")).lower()
    if name == "heuristic":
        return HeuristicDepthEstimator()
    if name in ("depth_anything", "depth_anything_v2"):
        return DepthAnythingV2Estimator()
    raise ValueError(f"unknown depth estimator: {name!r}")

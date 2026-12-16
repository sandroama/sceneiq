"""SAM 2 segmentation wrapper (Phase 2).

Two implementations behind a common ``Segmenter`` interface:

  * ``MockSegmenter``     — synthesizes a mask the size of each detection bbox
                            so the rest of the pipeline can be tested without
                            installing SAM 2. Used by CI + the smoke script.
  * ``SAM2Segmenter``     — real SAM 2 backed by the ``sam2`` package from
                            ``facebookresearch/sam2``. Lazily loaded so import
                            stays cheap. Use on a GPU box.

Both produce ``MaskedDetection`` objects so downstream tracking / scene-graph
code is unaware of which segmenter was used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.schemas import Detection


@dataclass
class MaskedDetection:
    """A detection plus a binary mask aligned to the frame."""

    detection: Detection
    mask: np.ndarray  # uint8 array, same H×W as the frame


class Segmenter(ABC):
    @abstractmethod
    def segment(self, frame: Frame, detections: list[Detection]) -> list[MaskedDetection]: ...


class MockSegmenter(Segmenter):
    """Deterministic mock — fills the bbox region with 255 in a 0/255 mask."""

    def segment(self, frame: Frame, detections: list[Detection]) -> list[MaskedDetection]:
        if frame.bgr is None:
            return []
        h, w = frame.bgr.shape[:2]
        out: list[MaskedDetection] = []
        for det in detections:
            mask = np.zeros((h, w), dtype=np.uint8)
            x1 = max(0, min(w - 1, det.bbox.x1))
            x2 = max(0, min(w - 1, det.bbox.x2))
            y1 = max(0, min(h - 1, det.bbox.y1))
            y2 = max(0, min(h - 1, det.bbox.y2))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 255
            out.append(MaskedDetection(detection=det, mask=mask))
        return out


class SAM2Segmenter(Segmenter):
    """Real SAM 2 backed by ``sam2``.

    Heavy: the SAM 2 hiera-tiny weights are ~150 MB; SAM 2 hiera-large is ~2.4 GB.
    On CPU, segmentation is ~10–30s per frame for hiera-tiny — usable for the
    demo but not for batch eval. Use a GPU box for any RQ table.

    Args:
        model: HF Hub or local checkpoint path
        device: ``"cpu"`` | ``"cuda"`` | ``"mps"``
    """

    def __init__(self, model: str = "facebook/sam2-hiera-tiny", device: str = "cpu"):
        self._model_name = model
        self._device = device
        self._predictor: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._predictor is not None:
            return
        try:
            # SAM 2 is not on PyPI as of 2026-04 — the user installs it from
            # facebookresearch/sam2. Keep the import error helpful.
            from sam2.build_sam import build_sam2  # type: ignore
            from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        except ImportError as e:  # pragma: no cover  — Phase 2 GPU run
            raise ImportError(
                "SAM 2 is not installed. Install it from facebookresearch/sam2:\n"
                "  pip install git+https://github.com/facebookresearch/sam2.git"
            ) from e

        sam = build_sam2(self._model_name, device=self._device)
        self._predictor = SAM2ImagePredictor(sam)

    def segment(self, frame: Frame, detections: list[Detection]) -> list[MaskedDetection]:
        if not detections or frame.bgr is None:
            return []
        self._ensure_loaded()
        assert self._predictor is not None

        # OpenCV → RGB
        rgb = frame.bgr[..., ::-1].copy()
        self._predictor.set_image(rgb)

        out: list[MaskedDetection] = []
        for det in detections:
            box = np.array([[det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2]])
            masks, scores, _ = self._predictor.predict(box=box, multimask_output=False)
            mask = (
                (masks[0].astype(np.uint8) * 255)
                if masks is not None and len(masks)
                else np.zeros(rgb.shape[:2], dtype=np.uint8)
            )
            out.append(MaskedDetection(detection=det, mask=mask))
        return out

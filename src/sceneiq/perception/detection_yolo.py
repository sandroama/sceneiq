"""YOLO baseline detector (Phase 1).

Wraps Ultralytics YOLO so the rest of the pipeline doesn't depend on the
ultralytics API directly. Using yolov8n by default for fast development —
swap to yolov8x via configs/base.yaml for the eval runs.
"""

from __future__ import annotations

from collections.abc import Iterable

from sceneiq.ingestion.video_loader import Frame
from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


class YOLODetector:
    """Loads a YOLO model on demand. Inference is per-frame.

    Heavy ML imports happen on first detection, not at module import — so
    importing the package stays cheap (matters for tests + tooling).
    """

    def __init__(
        self,
        model: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        self._model_name = model
        self._conf = conf_threshold
        self._iou = iou_threshold
        self._model = None  # loaded lazily

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics not installed — run `pip install -e .` from the repo root."
            ) from e
        self._model = YOLO(self._model_name)

    def detect(self, frame: Frame) -> FrameDetections:
        """Run detection on one frame. Returns empty FrameDetections on error."""
        self._ensure_loaded()
        assert self._model is not None
        results = self._model.predict(
            frame.bgr,
            conf=self._conf,
            iou=self._iou,
            verbose=False,
        )
        detections: list[Detection] = []
        if results:
            r = results[0]
            names = r.names if hasattr(r, "names") else {}
            if r.boxes is not None:
                for box in r.boxes:
                    xyxy = box.xyxy[0].tolist()
                    label = names.get(int(box.cls[0]), str(int(box.cls[0])))
                    detections.append(
                        Detection(
                            frame_index=frame.frame_index,
                            timestamp_ms=frame.timestamp_ms,
                            label=label,
                            confidence=float(box.conf[0]),
                            bbox=BoundingBox(*[int(round(c)) for c in xyxy]),
                        )
                    )
        return FrameDetections(
            frame_index=frame.frame_index,
            timestamp_ms=frame.timestamp_ms,
            detections=detections,
        )

    def detect_many(self, frames: Iterable[Frame]) -> list[FrameDetections]:
        return [self.detect(f) for f in frames]

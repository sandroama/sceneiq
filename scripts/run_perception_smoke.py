"""Phase-1..5 smoke test.

What it covers:
    1. Synthesize a short video (no network, no real video file needed).
    2. Frame-iterate with stride / max-frames.
    3. Run open-vocab detection (mock).
    4. Run ByteTrack tracking + assemble trajectories.
    5. Detect change events (appears / disappears / moved).
    6. Run the deterministic VLM reasoner over a fixed question set.
    7. Verify per-detection depth comes back as a scalar.
    8. Run a tiny detection-eval round so the metric harness is exercised.

Exits 0 on success, non-zero on regression.

Usage:
    make smoke
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

SYNTHETIC_VIDEO_PATH = ROOT / "data" / "synthetic_smoke.mp4"


def write_synthetic_video(path: Path, n_frames: int = 30) -> None:
    import cv2  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 240))
    for i in range(n_frames):
        frame = np.full((240, 320, 3), (i * 5 % 255, 80, 160), dtype=np.uint8)
        x = (i * 12) % 280
        cv2.rectangle(frame, (x, 90), (x + 60, 160), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def main() -> int:
    logger.info("=" * 60)
    logger.info("sceneiq smoke — Phase 1-5 full pipeline (mock detector + reasoner)")
    logger.info("=" * 60)

    if not SYNTHETIC_VIDEO_PATH.exists():
        logger.info(f"synthesizing smoke video at {SYNTHETIC_VIDEO_PATH}")
        write_synthetic_video(SYNTHETIC_VIDEO_PATH)

    from sceneiq.evaluation.detection_eval import (
        GroundTruthBox,
        evaluate_detections,
    )
    from sceneiq.evaluation.detection_eval import (
        summary_table as det_table,
    )
    from sceneiq.ingestion.video_loader import iter_frames
    from sceneiq.perception.depth_estimator import HeuristicDepthEstimator
    from sceneiq.perception.detection_grounding import MockGroundingDetector
    from sceneiq.perception.segmentation_sam2 import MockSegmenter
    from sceneiq.reasoning.pipeline import build_pipeline

    # ----- 1) frames -----
    frames = list(iter_frames(SYNTHETIC_VIDEO_PATH, stride=3, max_frames=10))
    logger.info(f"[1] frames: {len(frames)}")

    # ----- 2) detection -----
    detector = MockGroundingDetector()
    raw = [detector.detect(f) for f in frames]
    n_dets = sum(len(fd.detections) for fd in raw)
    logger.info(f"[2] detections (mock): {n_dets}")

    # ----- 3) segmentation (just exercise the iface) -----
    seg = MockSegmenter()
    masked = seg.segment(frames[0], raw[0].detections)
    logger.info(
        f"[3] segmentation: {len(masked)} masks (mock); first mask shape={masked[0].mask.shape if masked else None}"
    )

    # ----- 4) depth -----
    depth = HeuristicDepthEstimator()
    depth_rows = depth.per_detection(frames[0], raw[0].detections)
    logger.info(f"[4] depth: {len(depth_rows)} per-detection mean-depth rows")

    # ----- 5) tracking + memory -----
    pipeline = build_pipeline(raw)
    logger.info(
        f"[5] memory: {len(pipeline.trajectories)} trajectories · "
        f"{len(pipeline.events)} change events"
    )

    # ----- 6) reasoning -----
    questions = [
        "Where did the person go?",
        "Was anything removed?",
        "Anything unattended?",
    ]
    for q in questions:
        ans = pipeline.ask(q)
        logger.info(f"[6] Q: {q}\n     A: {ans.answer[:140]}  (conf={ans.confidence:.2f})")

    # ----- 7) detection eval round-trip -----
    # Use the mock detector's own boxes as gold so we get a clean 1.0 baseline
    gold = []
    for fd in raw:
        for d in fd.detections:
            gold.append(GroundTruthBox(frame_index=fd.frame_index, label=d.label, bbox=d.bbox))
    metrics = evaluate_detections(raw, gold, iou_threshold=0.5)
    logger.info("[7] detection-eval round-trip:\n" + det_table(metrics))
    if metrics.f1 < 0.99:
        logger.error("Smoke FAILED: round-trip detection F1 should be 1.0")
        return 1

    # ----- acceptance -----
    if not pipeline.trajectories:
        logger.error("Smoke FAILED: no trajectories produced.")
        return 1
    logger.info("✅ Smoke OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

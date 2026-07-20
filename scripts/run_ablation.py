"""Phase 6 — run the per-module ablation against the smoke video.

If the smoke video doesn't exist yet, synthesize it (same path as the
perception smoke). Reports land in `docs/results/phase6_*.md`.

Usage:
    python scripts/run_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sceneiq.evaluation.ablation_runner import (  # noqa: E402
    SCENE_QA_GOLD,
    VARIANTS,
    run_ablation,
    write_reports,
)

SMOKE_VIDEO = ROOT / "data" / "synthetic_smoke.mp4"


def _ensure_smoke_video() -> None:
    if SMOKE_VIDEO.exists():
        return
    import cv2

    SMOKE_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(SMOKE_VIDEO), fourcc, 10.0, (320, 240))
    for i in range(30):
        frame = np.full((240, 320, 3), (i * 5 % 255, 80, 160), dtype=np.uint8)
        x = (i * 12) % 280
        cv2.rectangle(frame, (x, 90), (x + 60, 160), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def main() -> int:
    _ensure_smoke_video()
    logger.info(f"running ablation: {len(VARIANTS)} variants × {len(SCENE_QA_GOLD)} questions")

    report = run_ablation(SMOKE_VIDEO)
    rqg1, rqg2, rqg3, _json = write_reports(report, ROOT / "docs" / "results")

    logger.info(f"wrote {rqg1.name}, {rqg2.name}, {rqg3.name}")
    for s in report.summaries:
        logger.info(
            f"  {s.variant:<24} answer-acc={s.answer_accuracy:.2f}  "
            f"citation-acc={s.citation_grounding_accuracy:.2f}  "
            f"conf={s.confidence_avg:.2f}  latency={s.latency_avg_ms:.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

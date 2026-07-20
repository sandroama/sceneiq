"""Detection evaluation — IoU + per-class precision / recall / F1.

A small, dependency-light harness for the Phase-1 detection-mAP table. We
explicitly do *not* use pycocotools here — overkill for the scale we need,
and pycocotools doesn't install cleanly on every dev box.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from sceneiq.perception.schemas import BoundingBox, Detection, FrameDetections


@dataclass(frozen=True)
class GroundTruthBox:
    frame_index: int
    label: str
    bbox: BoundingBox


@dataclass
class DetectionMetrics:
    n_frames: int
    n_predictions: int
    n_ground_truth: int
    iou_mean: float        # over true-positive matches; 0 if none
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n_frames": self.n_frames,
            "n_predictions": self.n_predictions,
            "n_ground_truth": self.n_ground_truth,
            "iou_mean": round(self.iou_mean, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


def iou(a: BoundingBox, b: BoundingBox) -> float:
    """Standard IoU between two pixel bboxes."""
    inter_x1, inter_y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    inter_x2, inter_y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def evaluate_detections(
    predictions: Iterable[FrameDetections],
    ground_truth: Iterable[GroundTruthBox],
    *,
    iou_threshold: float = 0.5,
) -> DetectionMetrics:
    """Per-frame greedy matching of predictions to ground-truth boxes.

    A prediction is a TP iff it matches a same-class GT in the same frame at
    IoU ≥ ``iou_threshold``. Each GT box matches at most one prediction; ties
    broken by confidence (descending).
    """
    preds_by_frame: dict[int, list[Detection]] = {}
    for fd in predictions:
        preds_by_frame.setdefault(fd.frame_index, []).extend(fd.detections)

    gt_by_frame: dict[int, list[GroundTruthBox]] = {}
    for gt in ground_truth:
        gt_by_frame.setdefault(gt.frame_index, []).append(gt)

    n_pred = sum(len(v) for v in preds_by_frame.values())
    n_gt = sum(len(v) for v in gt_by_frame.values())

    tp = 0
    iou_sum = 0.0

    for fi, preds in preds_by_frame.items():
        gts = list(gt_by_frame.get(fi, []))
        used: set[int] = set()
        # Match high-confidence predictions first
        ranked = sorted(preds, key=lambda p: -p.confidence)
        for p in ranked:
            best_idx, best_iou = -1, 0.0
            for j, g in enumerate(gts):
                if j in used or g.label != p.label:
                    continue
                cur = iou(p.bbox, g.bbox)
                if cur > best_iou:
                    best_iou = cur
                    best_idx = j
            if best_idx >= 0 and best_iou >= iou_threshold:
                used.add(best_idx)
                tp += 1
                iou_sum += best_iou

    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    iou_mean = iou_sum / tp if tp else 0.0

    n_frames = len(preds_by_frame.keys() | gt_by_frame.keys())
    return DetectionMetrics(
        n_frames=n_frames,
        n_predictions=n_pred,
        n_ground_truth=n_gt,
        iou_mean=iou_mean,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def summary_table(metrics: DetectionMetrics) -> str:
    rows = [
        ("Frames", metrics.n_frames),
        ("Predictions", metrics.n_predictions),
        ("Ground-truth boxes", metrics.n_ground_truth),
        ("IoU mean (TP)", f"{metrics.iou_mean:.3f}"),
        ("Precision", f"{metrics.precision:.3f}"),
        ("Recall", f"{metrics.recall:.3f}"),
        ("F1", f"{metrics.f1:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in rows)

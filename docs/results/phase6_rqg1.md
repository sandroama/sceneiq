# Phase 6 — RQ-G1: per-module ablation

Each variant turns on one more module. Same hand-labeled grounded-QA set.

| Variant | N | Answer acc | Citation acc | Avg conf | Latency (ms) |
|---|---|---|---|---|---|
| **V1_detection_only** | 32 | 0.12 | 0.62 | 0.34 | 0.00 |
| **V2_with_tracking** | 32 | 0.81 | 0.88 | 0.51 | 0.01 |
| **V3_with_change_events** | 32 | 0.94 | 1.00 | 0.55 | 0.01 |
| **V4_full** | 32 | 0.94 | 1.00 | 0.55 | 0.01 |

## Variant descriptions

- **V1_detection_only** — Detection-only, no tracking, no change-event memory
- **V2_with_tracking** — V1 + ByteTrack tracking → trajectories
- **V3_with_change_events** — V2 + change-event timeline (appears/disappears/moved)
- **V4_full** — Full system — same as V3 + reasoner uses memory

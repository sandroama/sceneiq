# Usage — sceneiq

Practical cookbook. For *what is this* see [`README.md`](../README.md); for *how is it built* see [`architecture.md`](architecture.md); for *what was measured* see [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

## Setup (one-time)

```bash
git clone https://github.com/sandroama/sceneiq.git && cd sceneiq
python3.12 -m venv .venv && source .venv/bin/activate
make install-dev
```

Heavyweight deps (SAM 2, Depth Anything, YOLO weights) are lazy-loaded. The smoke pipeline runs **without any model downloads** by using a synthetic-video generator, a deterministic mock detector, and the rule-based `DeterministicVLMReasoner`. The GPU backends (Grounding DINO, SAM 2, Depth Anything v2, Qwen2-VL) are documented future drop-ins and are not exercised by the smoke / API — see [`NEXT_STEPS.md`](../NEXT_STEPS.md).

## Common workflows

### 1. Run the smoke test (≤45s, CPU only, no network)

```bash
make smoke
```

End-to-end on a synthetic video: frame-iterator → mock open-vocab detector → mock segmenter + heuristic depth (interface checks) → ByteTrack tracking → change-event memory → `DeterministicVLMReasoner` grounded QA → a detection-eval round-trip. Exits non-zero if no trajectories are produced or the round-trip F1 drops below 1.0. (Exact steps: [`scripts/run_perception_smoke.py`](../scripts/run_perception_smoke.py).)

### 2. Live demo

```bash
make api      # FastAPI on http://localhost:8000   /docs for Swagger UI
make ui       # Streamlit on http://localhost:8501
```

The dashboard has 4 tabs: **Upload & process · Ask the scene · Ablation runner · Methodology**. Drag in any short MP4; the pipeline returns object tracks, change events, and grounded-answer evidence.

### 3. Upload a video and process it

```bash
curl -X POST http://localhost:8000/v1/upload \
  -F "file=@my_clip.mp4" \
  -F "stride=10" \
  -F "max_frames=60"
```

Returns `{"video_id": "…", "n_frames": …, "n_tracks": …, "n_events": …}`. `stride` controls frame skipping; `max_frames` caps total processed frames so memory stays bounded.

### 4. Ask the scene a question

```bash
curl "http://localhost:8000/v1/ask?video_id=ID_FROM_UPLOAD&question=How+many+people+entered+from+the+left?"
```

Returns the answer plus the **evidence** array — each entry pins the answer to a specific track id, frame index, or change event so claims are auditable.

### 5. Inspect the scene state

```bash
curl http://localhost:8000/v1/scene/ID_FROM_UPLOAD
```

Returns the full structured scene: `n_frames` / `n_tracks` / `n_events`, the per-track trajectories (capped at 8), and the change-event timeline (capped at 20). Useful for debugging when an answer feels wrong — you can see exactly what perception output the QA layer received.

### 6. Reproduce the V1–V4 ablation

```bash
python scripts/run_ablation.py
# writes docs/results/phase6_ablation.json + docs/results/phase6_rqg{1,2,3}.md
```

The ablation toggles **detection only (V1) → +tracking (V2) → +change events (V3) → +VLM grounding (V4)** and measures answer accuracy + citation grounding at each step. The Phase 6 finding: **tracking is the +69pp win** (V1 0.125 → V2 0.812 answer accuracy, n=32; 95% CI [+0.531, +0.844], McNemar p = 4.8e-7 — run `python scripts/compute_cis.py`); the failure taxonomy is 100% perception, 0% reasoning.

### 7. Validate a real-video QA corpus manifest

Real-video eval corpora (NEXT_STEPS Lane A) are described by a **versioned
JSON manifest** — schema `1.0`, defined in `src/sceneiq/data/corpus_manifest.py`.
The manifest pins, per clip: file path, SHA-256, fps, frame count, and explicit
provenance (a `source_url` + license, or `owned_recording` with
`consent_recorded`). Per question: category, gold substrings, evidence-frame
windows (bounds-checked against the clip), and annotators.

```bash
# schema + cross-reference validation, prints corpus-readiness stats
sceneiq-validate-corpus path/to/MANIFEST.json

# additionally verify every media file exists and matches its SHA-256
sceneiq-validate-corpus path/to/MANIFEST.json --verify-media
```

Start from the template at [`docs/qa_corpus_template.json`](qa_corpus_template.json)
(placeholder hashes — replace with `shasum -a 256 <clip>` output before
`--verify-media`). The stats output reports question counts per category/clip,
evidence-annotation rate, double-annotation rate, and adjudicated count — the
readiness numbers Lane A is gated on. No real-video corpus is claimed yet.

## Tips

- **`stride=10` is the sweet spot** for short demo clips (few seconds); raise it for longer videos to keep latency reasonable.
- **The pipeline is detector-pluggable**. Any detector exposing `detect(frame) -> FrameDetections` (and optionally `detect_many`) slots in — `perception/detection_yolo.py` and `perception/detection_grounding.py` (open-vocab) both satisfy this. The CPU default used by the smoke / API is `MockGroundingDetector`.
- **The reasoner is rule-based in CI** for determinism: `DeterministicVLMReasoner` in `reasoning/vlm_qa.py`. The GPU path is `Qwen2VLReasoner` (same `VLMReasoner` interface), which is a documented stub and not run on CPU.
- **`/v1/upload` is multipart** — Streamlit uploads a file from your local disk; for programmatic use, send the bytes via a regular `multipart/form-data` POST.
- **Change events are content-aware**, not just frame-diff: they fire when an object enters / exits / changes track in a way that semantically matters for QA.

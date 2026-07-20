# API Reference — sceneiq

FastAPI service defined in [`src/sceneiq/api/main.py`](../src/sceneiq/api/main.py). Run it with:

```bash
make api          # uvicorn sceneiq.api.main:app --reload
```

OpenAPI 3.1 spec is committed at [`openapi.json`](openapi.json) and served live at `http://localhost:8000/openapi.json` while the server runs. Swagger UI: `http://localhost:8000/docs`.

**Base URL**: `http://localhost:8000`.
**Auth**: none.
**State**: in-memory `_SCENES: dict[str, ScenePipeline]`. Restarting the server drops all uploaded scenes — production deployment should swap this for Redis or disk-backed storage (see [`DEVELOPMENT.md`](DEVELOPMENT.md)).
**Detector**: the upload route builds the pipeline with the CPU-friendly `MockGroundingDetector` (deterministic, offline). The GPU detector/VLM backends are documented future drop-ins and are not wired into this service — see [`NEXT_STEPS.md`](../NEXT_STEPS.md).

---

## `GET /health` · meta

Liveness probe plus scene-store cardinality.

**Response 200** — `HealthResponse`
```json
{"status": "ok", "version": "0.1.0", "n_scenes": 3}
```

---

## `POST /v1/upload` · video

Accept a video file, run the perception pipeline (mock detector → ByteTrack → memory/change events), register the scene under a server-assigned `video_id`. The file part is **multipart/form-data**; `stride` and `max_frames` are **query parameters**.

**Query parameters**
| Name | Type | Required | Default | Notes |
|---|---|---|:---:|---|
| `stride` | int | — | `10` | Frame-skip stride. |
| `max_frames` | int | — | `60` | Hard cap on processed frames. |

**Form fields (multipart/form-data)**
| Field | Type | Required | Notes |
|---|---|:---:|---|
| `file` | binary | ✓ | Video file (anything OpenCV can decode — MP4 / MOV / …). |

**Response 200** — `UploadResponse`
| Field | Type | Notes |
|---|---|---|
| `video_id` | string | 12-char hex id; use it in `/v1/ask` and `/v1/scene/{id}`. |
| `n_frames` | int | Frames actually processed (after stride / cap). |
| `n_tracks` | int | Distinct ByteTrack track ids. |
| `n_events` | int | Change events captured by the memory layer. |

```bash
curl -X POST "http://localhost:8000/v1/upload?stride=10&max_frames=60" \
  -F "file=@my_clip.mp4"
```

**Errors**
- `422` — request validation failure (e.g. missing `file`).
- `500` — video processing failed (corrupt/undecodable video); the detail echoes the underlying exception.

---

## `GET /v1/ask` · qa

Ask a grounded question about a previously uploaded video. The `DeterministicVLMReasoner` routes the question over the per-object trajectories and change-event timeline and returns the answer with explicit evidence frames.

**Query parameters**
| Name | Type | Required | Notes |
|---|---|:---:|---|
| `video_id` | string | ✓ | From `/v1/upload`. |
| `question` | string | ✓ | Natural-language question. |

**Response 200** — `AskResponse`
| Field | Type | Notes |
|---|---|---|
| `video_id` | string | Echoed back. |
| `question` | string | Echoed back. |
| `answer` | string | The grounded answer. |
| `confidence` | float | `[0.0, 1.0]` — reasoner-reported confidence. |
| `evidence` | array | Citation frames (see below). |

Each `evidence` entry is the serialized `EvidenceFrame`:
```json
{"frame_index": 8, "track_id": 1, "label": "person", "note": "first seen"}
```
(`track_id` and `label` may be `null` when the answer is not tied to a specific track.)

```bash
curl "http://localhost:8000/v1/ask?video_id=ID_FROM_UPLOAD&question=Where+did+the+person+go%3F"
```

**Errors**
- `404` — `video_id` not in the in-memory scene store.
- `422` — missing `video_id` or `question`.

---

## `GET /v1/scene/{video_id}` · video

Return the full structured scene state (the pipeline `summary()`). Useful for client UIs and for debugging *why the QA layer gave an answer*.

**Path parameter**: `video_id` (string, required).

**Response 200** — JSON object (schema-loose; `additionalProperties: true` in the spec)
```json
{
  "n_frames": 10,
  "n_tracks": 7,
  "n_events": 8,
  "tracks": [
    {"track_id": 1, "label": "person", "n_observations": 9,
     "first_seen_frame": 0, "last_seen_frame": 27}
  ],
  "events": [
    {"kind": "appears", "track_id": 1, "label": "person",
     "frame_index": 0, "detail": "first seen at frame 0"}
  ]
}
```
`tracks` is capped at the first 8 trajectories and `events` at the first 20. `kind` is one of `appears` / `disappears` / `moved`.

**Errors**
- `404` — unknown `video_id`.

---

## Error model

Standard FastAPI errors:
```json
{"detail": "unknown video_id: not-a-real-id"}
```

| Status | Meaning |
|---|---|
| `200` | Success |
| `404` | `video_id` not in scene store (`/v1/ask`, `/v1/scene/{id}`) |
| `422` | Request validation failure |
| `500` | Video processing error (`/v1/upload`) |

`404` and `500` are raised in handler code via `HTTPException` and are therefore not enumerated in the auto-generated `openapi.json` (which lists only the `200` / `422` responses FastAPI infers from the signatures).

---

## Regenerating `openapi.json`

The committed [`openapi.json`](openapi.json) is the spec emitted by this app. To refresh it after changing routes or schemas, dump `app.openapi()`:

```python
import json
from sceneiq.api.main import app

with open("docs/openapi.json", "w") as f:
    json.dump(app.openapi(), f, indent=2)
```

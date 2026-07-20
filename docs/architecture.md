# Architecture

## Layered design

```
                    ┌──────────────────┐
                    │   FastAPI        │  ◄── /v1/upload  /v1/ask  /health
                    └────────┬─────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
  ┌──────────┐        ┌────────────┐        ┌──────────┐
  │Question  │        │  Reasoner  │        │ Evidence │
  │ Router   │        │   (VLM)    │        │Collector │
  └────┬─────┘        └──────┬─────┘        └────┬─────┘
       │                     │                   │
       └─────────────┬───────┴─────────┬─────────┘
                     ▼                 ▼
              ┌────────────────────────────┐
              │      Scene Memory          │
              │  trajectories + change-det │
              │  + scene-graph index       │
              └─────────────┬──────────────┘
                            │
                ┌───────────┼─────────────┐
                ▼           ▼             ▼
         ┌──────────┐  ┌─────────┐  ┌─────────────┐
         │ Tracker  │  │   SAM 2 │  │   Depth     │
         │ ByteTrack│  │  masks  │  │  Anything   │
         └─────┬────┘  └────┬────┘  └──────┬──────┘
               └────────────┼──────────────┘
                            ▼
                   ┌────────────────┐
                   │   Detector     │  ◄── YOLO + GroundingDINO
                   └───────┬────────┘
                           │
                           ▼
                   ┌────────────────┐
                   │ Frame Sampler  │  ◄── stride / max_frames / resize
                   └───────┬────────┘
                           │
                           ▼
                   ┌────────────────┐
                   │  Video Input   │
                   └────────────────┘
```

## Why this layout

- **Each box is independently swappable.** YOLO ↔ GroundingDINO ↔ Florence-2; ByteTrack ↔ DeepSORT; Qwen2-VL ↔ LLaVA-NeXT. Modular for ablation.
- **Each box is individually evaluable.** Detection has mAP; tracking has IDF1; segmentation has IoU; QA has accuracy; citation has precision/recall.
- **Memory is the join key.** Per-object trajectories + scene-graph index let the VLM answer temporal questions without re-running perception.
- **The smoke-test contract.** Every phase ends with a `make smoke` invocation that runs end-to-end on a synthetic video — no model can break the smoke without breaking CI.

## Data flow per question

```
question
   │
   ▼
question_router  ─►  decides which memory views to query
   │
   ▼
evidence_collector  ─►  fetches frames + bboxes for relevant times/objects
   │
   ▼
reasoner (VLM)  ─►  generates answer with frame_index citations
   │
   ▼
answer_grounder  ─►  validates each citation against memory
   │
   ▼
answer + verified citations
```

---

## Visual diagrams (Mermaid)

These render natively on GitHub. The ASCII diagrams above are the portable equivalent for plain-text viewers.

### Perception → memory → reasoning pipeline

```mermaid
flowchart LR
    V[Video file] --> FI[Frame iterator<br/>OpenCV]
    FI --> DET[Detection<br/>YOLO / Grounding DINO]
    DET --> SEG[SAM 2<br/>mask refinement]
    SEG --> TRK[ByteTrack<br/>frame-to-frame association]
    TRK --> DEP[Depth Anything<br/>monocular depth]
    DEP --> MEM[(Memory layer<br/>tracks + change events)]
    MEM --> VLM[VLM reasoning<br/>grounded QA]
    VLM --> ANS[Answer + evidence pointers]

    classDef perception fill:#dbeafe,stroke:#1d4ed8
    classDef mem fill:#fef3c7,stroke:#a16207
    classDef reason fill:#dcfce7,stroke:#15803d
    class FI,DET,SEG,TRK,DEP perception
    class MEM mem
    class VLM,ANS reason
```

### Upload + Ask request sequence

```mermaid
sequenceDiagram
    participant Client
    participant API as FastAPI
    participant Pipe as Pipeline
    participant Store as _SCENES (in-memory)

    Client->>API: POST /v1/upload (file, stride, max_frames)
    API->>Pipe: build pipeline + run perception
    Pipe-->>API: trajectories, change events
    API->>Store: register video_id → pipeline
    API-->>Client: UploadResponse {video_id, n_frames, n_tracks, n_events}

    Client->>API: GET /v1/ask?video_id=...&question=...
    API->>Store: lookup video_id
    Store-->>API: pipeline
    API->>Pipe: ask(question)
    Pipe->>Pipe: route question → memory view
    Pipe->>Pipe: VLM grounded QA with evidence
    Pipe-->>API: {answer, confidence, evidence[]}
    API-->>Client: AskResponse
```

### V1 → V4 ablation paths

```mermaid
flowchart TD
    V1[V1 — detection only] -->|+ ByteTrack| V2[V2 — with tracking]
    V2 -->|+ change events| V3[V3 — with change events]
    V3 -->|+ VLM grounding| V4[V4 — full pipeline]

    V1 -. 0.125 answer accuracy .-> M1[(Phase 6 result, n=32)]
    V2 -. 0.812 answer accuracy<br/>+69pp win .-> M1
    V3 -. citation grounding +0.25 .-> M1
    V4 -. failure taxonomy: 100% perception .-> M1

    classDef win fill:#dcfce7,stroke:#15803d,stroke-width:2px
    class V2 win
```

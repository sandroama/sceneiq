"""sceneiq — Video Scene Understanding Agent (Project G).

Top-level package. Submodules:
    - ingestion:  video → frames
    - perception: detection, segmentation, tracking, depth, pose
    - memory:     per-object trajectories, scene graph, change detection
    - reasoning:  VLM-based grounded QA + citation
    - evaluation: detection mAP, tracking IDF1, QA accuracy + grounding accuracy
    - api:        FastAPI service
"""

__version__ = "0.1.0"

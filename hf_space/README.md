---
title: sceneiq
emoji: 🎥
colorFrom: indigo
colorTo: pink
sdk: streamlit
sdk_version: "1.39.0"
app_file: app.py
pinned: true
license: mit
short_description: Video Scene Understanding Agent — detection + SAM 2 + tracking + depth + VLM.
tags:
  - video
  - computer-vision
  - sam2
  - vlm
---

# sceneiq on Hugging Face Spaces

This Space hosts the live demo of [sceneiq](https://github.com/sandroama/sceneiq).

The demo runs the full Phases 1–6 pipeline on CPU using the deterministic
offline backends (mock open-vocab detector + rule-based reasoner): upload a
video, see per-object trajectories + change events, and ask grounded questions
with cited evidence frames.

To swap in the GPU backends (SAM 2, Depth Anything v2, Qwen2-VL — already wired
behind the same interfaces), upgrade the Space hardware to T4 / A10 (paid).

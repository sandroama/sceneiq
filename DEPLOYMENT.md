# Deployment

> **Status: local-first.** There is **no hosted Hugging Face Space yet** — the
> demo runs locally on CPU via `make ui` (Streamlit) or `make api` (FastAPI). See
> [`docs/USAGE.md`](docs/USAGE.md#2-live-demo). This file is the *guide* for the
> eventual hosted GPU deployment; the hosted-demo Definition-of-Done item is still
> open in [`NEXT_STEPS.md`](NEXT_STEPS.md).

This project is designed to be **deployable for free** to several platforms. Recommended order:

1. **Hugging Face Spaces** — best for video / CV demos with optional GPU upgrade.
2. **Streamlit Community Cloud** — for the lightweight Phase 0 status dashboard.
3. **GitHub Pages** — for static eval reports.

CV pipelines need GPU for the heavy phases (SAM 2, Qwen2-VL). Plan for HF Space T4 / A10 once you ship Phase 2+.

---

## 1 · Hugging Face Spaces (recommended)

**Why HF Spaces:** CV models are first-class citizens here. Free CPU for the Phase-0 status dashboard; T4 / A10 for Phase 2+ when SAM 2 + VLM are running.

```bash
# 1. Create a new Space (Streamlit SDK)
#    Go to https://huggingface.co/new-space
#    SDK: Streamlit · Python 3.11 · CPU basic (free)
#    For Phase 2+: upgrade to T4 small (~$0.60/hr) when needed

# 2. Push the project root
cd sceneiq
git init
git remote add space https://huggingface.co/spaces/<your-user>/sceneiq

# 3. Set the Space's "app file" → hf_space/app.py via the Space UI

# 4. Push
git add -A && git commit -m "Initial deploy"
git push space main
```

**Set Space Secrets**:
- `HF_TOKEN` (for gated model weights — required for some VLMs)

**GPU upgrade timeline**:
- Phase 0 / 1 (detection only): CPU is fine
- Phase 2 (SAM 2): T4 or better
- Phase 5 (Qwen2-VL inference): A10G or H100 for reasonable latency

---

## 2 · Streamlit Community Cloud

For the Phase-0 status dashboard (no model inference needed).

```bash
# Repo must be public.
# Streamlit Cloud → New app
# Main file path: dashboard/app.py
```

Caveat: 1 GB RAM. Fine for Phase 0 / 1 with small detection models, will OOM on SAM 2 / VLM.

---

## 3 · FastAPI service (Fly.io / Render / Railway)

When you want a real video-processing endpoint:

### Fly.io with a `Dockerfile`

```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . .
RUN pip install -e .
EXPOSE 8000
CMD ["uvicorn", "sceneiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
fly launch --name sceneiq-api --no-deploy
fly secrets set HF_TOKEN=hf_...
fly deploy
```

GPU is harder on Fly free tier — for real Phase-2+ inference, prefer HF Spaces.

---

## 4 · Static result pages — GitHub Pages

Host the eval report + ablation tables + sample frame visualizations after Phase 6.

```bash
mv docs/EVALUATION_REPORT.md docs/index.md
# Settings → Pages → Source: docs/ on main
```

---

## Recommended deployment by phase

| Phase | What to deploy | Where |
|---|---|---|
| Phase 0 (now) | Status dashboard (placeholder UI) | Streamlit Cloud or HF Space CPU |
| Phase 1 (detection) | YOLO detection demo | HF Space CPU |
| Phase 2 (SAM 2) | + segmentation overlay | HF Space T4 |
| Phase 3 (tracking) | + tracking visualization | HF Space T4 |
| Phase 4 (depth) | + depth visualization | HF Space T4 |
| Phase 5 (VLM) | full grounded-QA demo | HF Space A10G |
| Phase 6 (final) | polished demo + report | HF Space + GitHub Pages |

---

## Cost notes

- HF Spaces CPU basic: **free**
- HF Spaces T4 small: ~$0.60/hr
- HF Spaces A10G: ~$1.05/hr
- Streamlit Community Cloud: **free** (CPU, 1 GB RAM, hibernates)
- Fly.io: **free** small instance + paid GPU add-on
- Render: **free** tier exists but no GPU
- GitHub Pages: **free**

**Pause GPU Spaces between recruiter demos.** Don't burn $14/day on an idle T4.

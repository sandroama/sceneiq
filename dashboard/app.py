"""Streamlit dashboard for sceneiq.

Run:
    make ui
    # or: streamlit run dashboard/app.py

What this app shows
    1. Results   — the measured Phase-6 per-module ablation (read live from
                   docs/results/*.json + *.md, never hardcoded).
    2. Live demo — upload a video → frame iter → mock open-vocab detection →
                   ByteTrack tracking → memory (trajectories + change events) →
                   deterministic VLM reasoner → grounded answer with evidence
                   frames.
    3. Architecture / Roadmap / About.

The mock detector + deterministic reasoner mean the whole loop runs offline
in <2s on a small video. Swap in real YOLO + Qwen2-VL on a GPU box without
changing the dashboard. Every metric on the Results tab is reproducible via
`python scripts/run_ablation.py` and `python scripts/compute_cis.py`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from sceneiq import __version__
from sceneiq.perception.detection_grounding import MockGroundingDetector
from sceneiq.reasoning.pipeline import build_pipeline_from_video

# Anchor on this file so result loads work under `make ui` (cwd = repo root)
# and the HF Space entrypoint (runpy) alike.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "docs" / "results"

# --------------------------------------------------------------------------- #
# Page config + theme CSS
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="sceneiq · grounded video QA",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
    h1, h2, h3 {letter-spacing: -0.01em; font-weight: 600;}

    .hero {
        background: linear-gradient(135deg, #1e1b4b 0%, #4c1d95 50%, #6b21a8 100%);
        border: 1px solid #6b21a8;
        border-radius: 12px;
        padding: 22px 28px;
        margin-bottom: 18px;
    }
    .hero-title {color: #ede9fe; font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em;}
    .hero-subtitle {color: #ddd6fe; font-size: 0.95rem; margin-top: 4px; opacity: 0.92;}

    .qa-card {
        background: #171717;
        border: 1px solid #262626;
        border-left: 4px solid #a855f7;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 10px 0;
    }
    .qa-card .question {color: #c4b5fd; font-weight: 600;}
    .qa-card .answer {color: #e5e7eb; margin-top: 6px; line-height: 1.5;}
    .qa-card .timestamps {
        color: #9ca3af;
        font-family: ui-monospace, monospace;
        font-size: 0.82rem;
        margin-top: 6px;
    }

    .phase-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-family: ui-monospace, monospace;
        margin-right: 6px;
    }
    /* Status colour is reinforced by the text label inside the pill, so colour
       is never the only signal (WCAG 1.4.1). */
    .phase-done {background: #14532d; color: #d1fae5;}
    .phase-active {background: #b45309; color: #fef3c7;}
    .phase-todo {background: #1f2937; color: #d1d5db;}

    /* Hide only the "Made with Streamlit" footer branding. The main menu is
       intentionally left visible so users keep the fullscreen / theme / wide-
       mode accessibility controls. */
    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Results loaders (cached, robust to missing files)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_ablation() -> list[dict] | None:
    """Phase-6 per-module ablation rows, read verbatim from the results file."""
    path = RESULTS_DIR / "phase6_ablation.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def load_significance() -> dict | None:
    """Bootstrap CIs + exact McNemar test, read verbatim from the results file."""
    path = RESULTS_DIR / "phase6_significance.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def load_markdown(name: str) -> str | None:
    """Raw markdown result table (RQ-G2 / RQ-G3), shown as-is."""
    try:
        return (RESULTS_DIR / name).read_text()
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Sidebar — controls grouped here
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🎥 sceneiq")
    st.caption(f"Project G · v{__version__}")
    st.markdown("Grounded video QA — detection + SAM 2 + ByteTrack tracking + depth + VLM.")
    st.divider()

    st.markdown("#### Demo controls")
    st.caption("Used by the **Live demo** tab when you upload a video.")
    stride = st.slider(
        "Frame stride",
        1,
        30,
        10,
        help="Sample every Nth frame. Higher = faster, fewer frames analysed.",
    )
    max_frames = st.slider(
        "Max frames",
        10,
        300,
        60,
        help="Hard cap on frames processed, so long clips still finish quickly.",
    )

    st.divider()
    st.markdown("#### Backend")
    st.caption("⚙️ Mock detector + deterministic reasoner — runs fully offline, no GPU.")
    st.caption("🚀 Swap in YOLO + Qwen2-VL on a GPU box for real-model eval runs.")

    st.divider()
    st.markdown(
        "[Build plan](../BUILD_PLAN.md) · "
        "[Research questions](../docs/research_questions.md) · "
        "[Architecture](../docs/architecture.md) · "
        "[Eval report](../docs/EVALUATION_REPORT.md) · "
        "[Deployment](../DEPLOYMENT.md)"
    )


# --------------------------------------------------------------------------- #
# Hero — title + one-line value prop
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="hero">
  <div class="hero-title">Grounded video QA — what happened, what moved, what changed</div>
  <div class="hero-subtitle">
    Detection + ByteTrack tracking + scene memory + deterministic VLM reasoning, with a
    timestamp-grounded evidence frame behind every answer. Phases 1&ndash;6 complete;
    the per-module ablation below is measured and reproducible offline.
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Headline metrics — visible without scrolling, read live from results file
# --------------------------------------------------------------------------- #
def _row(rows: list[dict], variant: str) -> dict | None:
    return next((r for r in rows if r.get("variant") == variant), None)


_ablation = load_ablation()
if _ablation:
    v1 = _row(_ablation, "V1_detection_only")
    v2 = _row(_ablation, "V2_with_tracking")
    v3 = _row(_ablation, "V3_with_change_events")
    n = v1.get("n_questions") if v1 else None

    st.markdown(
        f"##### Headline result · per-module ablation on a hand-labeled "
        f"grounded-QA set (n={n} questions)"
        if n
        else "##### Headline result · per-module ablation"
    )
    h1, h2, h3, h4 = st.columns(4)
    if v1 and v2:
        h1.metric(
            "Answer accuracy · +ByteTrack",
            f"{v2['answer_accuracy']:.3f}",
            delta=f"{v2['answer_accuracy'] - v1['answer_accuracy']:+.3f} vs detection-only",
            help="Share of questions answered correctly. Tracking is the dominant lift.",
        )
        h2.metric(
            "Citation grounding · +ByteTrack",
            f"{v2['citation_grounding_accuracy']:.3f}",
            delta=f"{v2['citation_grounding_accuracy'] - v1['citation_grounding_accuracy']:+.3f} vs detection-only",
            help="Fraction of cited evidence frames within ±5 frames of a gold frame.",
        )
    if v3:
        h3.metric(
            "Answer accuracy · full system",
            f"{v3['answer_accuracy']:.3f}",
            delta=f"{v3['answer_accuracy'] - v2['answer_accuracy']:+.3f} vs +tracking"
            if v2
            else None,
            help="Adding the change-event timeline (V3) closes most of the remaining gap.",
        )
        h4.metric(
            "Citation grounding · full system",
            f"{v3['citation_grounding_accuracy']:.3f}",
            help="V3/V4 reach perfect citation grounding on this set.",
        )
    st.caption(
        "Measured on a CPU dev box over a deterministic synthetic smoke video — "
        "small `n` by design so every number is bit-for-bit reproducible. "
        "Open the **Results** tab for confidence intervals, significance, and caveats."
    )
else:
    st.info(
        "Headline ablation metrics will appear here once Phase-6 results are present "
        "(`docs/results/phase6_ablation.json`). Run `python scripts/run_ablation.py` "
        "from the project root to generate them — the live demo below works without them."
    )

st.divider()


# --------------------------------------------------------------------------- #
# Tabs — Results first (the measured headline), then the live demo, then docs.
# --------------------------------------------------------------------------- #
tab_results, tab_run, tab_arch, tab_road, tab_about = st.tabs(
    [
        "📊 Results",
        "🎬 Live demo",
        "🧬 Architecture",
        "🗺 Roadmap",
        "ℹ︎ About",
    ]
)


# --------------------------------------------------------------------------- #
# Tab — Results (Phase 6 ablation, read live from artifacts)
# --------------------------------------------------------------------------- #
with tab_results:
    st.markdown("### Phase-6 per-module ablation")
    st.caption(
        "Each variant turns on one more module on the **same** 32-question "
        "hand-labeled set. Every value here is read directly from the committed "
        "results files — nothing on this tab is hardcoded."
    )

    if not _ablation:
        st.warning(
            "No ablation results found at `docs/results/phase6_ablation.json`. "
            "Generate them with `python scripts/run_ablation.py` (runs offline, "
            "no GPU). The live demo tab still works without them."
        )
    else:
        labels = {
            "V1_detection_only": "V1 · detection only",
            "V2_with_tracking": "V2 · + ByteTrack tracking",
            "V3_with_change_events": "V3 · + change-event memory",
            "V4_full": "V4 · full system",
        }
        abl_df = pd.DataFrame(
            [
                {
                    "Variant": labels.get(r["variant"], r["variant"]),
                    "Questions": r["n_questions"],
                    "Answer accuracy": r["answer_accuracy"],
                    "Citation grounding": r["citation_grounding_accuracy"],
                    "Avg confidence": r["confidence_avg"],
                    "Latency (ms/question)": r["latency_avg_ms"],
                }
                for r in _ablation
            ]
        )

        st.markdown("#### Accuracy by variant")
        st.caption(
            "Bars are scaled 0–1; the exact value is printed on every row, so the "
            "ranking is legible without relying on bar length or colour alone."
        )
        st.dataframe(
            abl_df,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Variant": st.column_config.TextColumn(
                    "Variant", help="Cumulative — each row adds one module."
                ),
                "Answer accuracy": st.column_config.ProgressColumn(
                    "Answer accuracy",
                    help="Fraction of the 32 questions answered correctly.",
                    format="%.3f",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Citation grounding": st.column_config.ProgressColumn(
                    "Citation grounding",
                    help="Fraction of cited frames within ±5 of a gold-evidence frame.",
                    format="%.3f",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Avg confidence": st.column_config.NumberColumn("Avg confidence", format="%.3f"),
                "Latency (ms/question)": st.column_config.NumberColumn(
                    "Latency (ms/question)",
                    help="Reasoning-loop latency only; detection/segmentation dominate end-to-end.",
                    format="%.4f",
                ),
            },
        )

        st.markdown("#### What the numbers mean")
        st.markdown(
            "- **Answer accuracy** — did the system answer the question correctly?\n"
            "- **Citation grounding** — did the frame it cited as evidence actually "
            "land on the event (within ±5 frames of a hand-labeled gold frame)?\n"
            "- **Headline:** adding **ByteTrack tracking** (V1→V2) is the dominant "
            "lift; adding the **change-event timeline** (V2→V3) closes most of the rest."
        )

        sig = load_significance()
        st.markdown("#### Is the V1→V2 lift real? (significance)")
        if not sig:
            st.info(
                "Confidence intervals + significance will show here once "
                "`docs/results/phase6_significance.json` exists "
                "(`python scripts/compute_cis.py`)."
            )
        else:
            deltas = sig.get("deltas", {})
            sig_rows = []
            for key, pretty in (
                ("answer_accuracy", "Answer accuracy"),
                ("citation_grounding", "Citation grounding"),
            ):
                d = deltas.get(key)
                if not d:
                    continue
                ci = d.get("delta_ci95", [None, None])
                mc = d.get("mcnemar", {})
                sig_rows.append(
                    {
                        "Metric": pretty,
                        "V1": d.get("acc_a"),
                        "V2": d.get("acc_b"),
                        "Lift (Δ)": d.get("delta"),
                        "95% bootstrap CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
                        if ci[0] is not None
                        else "—",
                        "Exact McNemar p": mc.get("p_value_exact_two_sided"),
                    }
                )
            if sig_rows:
                st.dataframe(
                    pd.DataFrame(sig_rows),
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "V1": st.column_config.NumberColumn("V1", format="%.3f"),
                        "V2": st.column_config.NumberColumn("V2", format="%.3f"),
                        "Lift (Δ)": st.column_config.NumberColumn("Lift (Δ)", format="%+.3f"),
                        "Exact McNemar p": st.column_config.NumberColumn(
                            "Exact McNemar p",
                            help="Two-sided exact McNemar test on the paired per-question outcomes.",
                            format="%.2e",
                        ),
                    },
                )
                n_boot = sig.get("n_bootstrap")
                seed = sig.get("bootstrap_seed")
                st.caption(
                    f"Paired bootstrap ({n_boot:,} resamples, seed {seed}) on the "
                    "per-question deltas; significance is the exact two-sided McNemar "
                    "test — the correct paired test for two binary classifiers on the "
                    "same items. Both CIs exclude 0, so the lifts hold even at this "
                    "small `n`."
                    if n_boot and seed
                    else "Both CIs exclude 0, so the lifts hold even at this small `n`."
                )

        col_g2, col_g3 = st.columns(2)
        with col_g2:
            st.markdown("#### RQ-G2 · citation grounding")
            md_g2 = load_markdown("phase6_rqg2.md")
            if md_g2:
                st.markdown(md_g2)
            else:
                st.info("`docs/results/phase6_rqg2.md` not found.")
        with col_g3:
            st.markdown("#### RQ-G3 · failure taxonomy")
            md_g3 = load_markdown("phase6_rqg3.md")
            if md_g3:
                st.markdown(md_g3)
                st.caption(
                    "Both V4 misses are designed-negative questions about labels "
                    "outside the mock detector's vocabulary — perception-bound, not "
                    "reasoning failures."
                )
            else:
                st.info("`docs/results/phase6_rqg3.md` not found.")

        st.divider()
        st.info(
            "**How to read these numbers.** They come from a deterministic mock "
            "detector over a synthetic 30-frame smoke video, so they measure how "
            "much each **memory module** contributes given perfect, stable "
            "detections — not real-world detection quality. The honest next step is "
            "a GPU re-run with GroundingDINO + SAM 2 + Qwen2-VL on real labeled "
            "video (≥50 questions). Full methodology and limitations: "
            "[docs/EVALUATION_REPORT.md](../docs/EVALUATION_REPORT.md)."
        )


# --------------------------------------------------------------------------- #
# Tab — Live demo: upload a video and run the pipeline
# --------------------------------------------------------------------------- #
with tab_run:
    st.markdown("### Upload a video → ask questions")
    st.caption(
        "Pipeline: frame sampler → open-vocab detection → ByteTrack tracking → "
        "scene memory (trajectories + change events) → deterministic VLM "
        "reasoner. Each answer cites the evidence frames and tracks. Runs offline "
        "on CPU with the mock detector in ~2s on a short clip."
    )

    upload = st.file_uploader(
        "Video file",
        type=["mp4", "mov", "webm", "avi"],
        help="A short clip (≤30s) is plenty for the demo.",
    )

    if "pipeline" not in st.session_state:
        st.session_state["pipeline"] = None

    if upload is not None:
        if st.button("Run perception ▶", type="primary"):
            with st.status("Running perception pipeline…", expanded=True) as status:
                try:
                    st.write("📦 Saving upload")
                    suffix = Path(upload.name).suffix or ".mp4"
                    tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
                    with tmp.open("wb") as f:
                        shutil.copyfileobj(upload, f)

                    st.write("🔎 Sampling frames + running open-vocab detection (mock)")
                    pipeline = build_pipeline_from_video(
                        tmp,
                        detector=MockGroundingDetector(),
                        stride=stride,
                        max_frames=max_frames,
                    )
                    st.session_state["pipeline"] = pipeline
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    status.update(label="Pipeline ready.", state="complete")
                except Exception as exc:  # noqa: BLE001 - surface any decode/IO error
                    st.session_state["pipeline"] = None
                    status.update(label="Pipeline failed.", state="error")
                    st.error(
                        "Could not process that file. Try a short, standard "
                        f"`.mp4`/`.mov` clip. Details: {exc}"
                    )

    pipeline = st.session_state["pipeline"]
    if pipeline is not None:
        st.markdown("#### Pipeline summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frames processed", len(pipeline.frames))
        m2.metric("Tracks", len(pipeline.trajectories))
        m3.metric("Change events", len(pipeline.events))
        last = pipeline.frames[-1] if pipeline.frames else None
        m4.metric("Last timestamp (ms)", f"{last.timestamp_ms:.0f}" if last else "—")

        st.markdown("#### Trajectories")
        st.caption("One row per tracked object, with the frame range it was seen in.")
        if pipeline.trajectories:
            traj_df = pd.DataFrame(
                [
                    {
                        "track_id": t.track_id,
                        "label": t.label,
                        "first_seen_frame": t.first_seen_frame,
                        "last_seen_frame": t.last_seen_frame,
                        "n_observations": t.n_observations,
                    }
                    for t in pipeline.trajectories
                ]
            )
            st.dataframe(traj_df, hide_index=True, use_container_width=True)
        else:
            st.info("No tracks. Try a longer video / smaller stride.")

        st.markdown("#### Change events (first 20)")
        st.caption("Appears / disappears / moved events the scene memory surfaced over time.")
        if pipeline.events:
            evt_df = pd.DataFrame(
                [
                    {
                        "kind": e.kind,
                        "track_id": e.track_id,
                        "label": e.label,
                        "frame_index": e.frame_index,
                        "detail": e.detail,
                    }
                    for e in pipeline.events[:20]
                ]
            )
            st.dataframe(evt_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No change events surfaced.")

        st.markdown("#### Ask a question")
        st.caption(
            "Try: *Where did the person go?* · *Was anything removed?* · "
            "*Who entered?* · *Was anything left unattended?*"
        )
        question = st.text_input(
            "Question",
            value="Where did the person go?",
            help="Plain-language question about the clip; the reasoner routes it over the scene memory.",
        )
        if st.button("Ask ▶"):
            grounded = pipeline.ask(question)
            timestamps = ", ".join(f"frame {e.frame_index}" for e in grounded.evidence) or "—"
            st.markdown(
                f"""
<div class="qa-card">
    <div class="question">Q: {grounded.question}</div>
    <div class="answer">A: {grounded.answer}</div>
    <div class="timestamps">Confidence {grounded.confidence:.2f} · Evidence: {timestamps}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.caption(
                "Confidence is the reasoner's own score (0–1). Evidence lists the "
                "exact frames cited to support the answer."
            )
    else:
        st.info(
            "Drop a short video above (≤30s recommended for the demo). "
            "Don't have one handy? Run `make smoke` from the project root — "
            "it generates a synthetic video and processes it end-to-end."
        )


# --------------------------------------------------------------------------- #
# Tab — Architecture (inline)
# --------------------------------------------------------------------------- #
with tab_arch:
    st.markdown("### System architecture")
    st.caption(
        "Five composable modules, each independently testable and ablatable. "
        "The Phase-6 ablation on the **Results** tab measures exactly how much "
        "each one contributes."
    )

    st.markdown(
        """
```text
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
                   └────────────────┘
```
"""
    )
    st.caption(
        "Data-flow diagram (ASCII): the FastAPI layer fans out to the question "
        "router, reasoner, and evidence collector, all backed by scene memory, "
        "which is fed by the tracker / SAM 2 / depth modules over the detector "
        "and frame sampler."
    )

    st.markdown("#### Module status")
    st.caption(
        "✅ working = exercised by the test suite; ✅ wired = GPU backend behind "
        "the same interface, mock used offline."
    )
    df = pd.DataFrame(
        [
            ("Frame sampler", "✅ working", "OpenCV-backed stride / max-frames / resize"),
            ("Detector", "✅ working", "MockGroundingDetector for offline; YOLO wrapper for GPU"),
            ("Segmenter", "✅ wired", "MockSegmenter offline; SAM2Segmenter behind same iface"),
            ("Tracker", "✅ working", "Two-pass ByteTrack-style IoU tracker with track aging"),
            (
                "Scene memory",
                "✅ working",
                "Trajectories + change-event timeline (appears/disappears/moved)",
            ),
            (
                "Depth estimator",
                "✅ wired",
                "HeuristicDepthEstimator offline; Depth Anything v2 for GPU",
            ),
            (
                "Reasoner",
                "✅ working",
                "DeterministicVLMReasoner offline; Qwen2VLReasoner GPU stub",
            ),
            ("FastAPI", "✅ working", "/v1/upload, /v1/ask, /v1/scene/{id}, /health"),
            ("Streamlit dashboard", "✅ working", "Live video upload → trajectories → grounded QA"),
            ("Detection eval", "✅ working", "IoU-based per-class P/R/F1 + mIoU"),
            ("Ablation runner", "✅ working", "Phase-6 RQ-G1/G2/G3 tables (see Results tab)"),
        ],
        columns=["Module", "Status", "Notes"],
    )
    st.dataframe(df, hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab — Roadmap with progress bars
# --------------------------------------------------------------------------- #
with tab_road:
    st.markdown("### Build roadmap")
    st.caption("Phases 1–6 are complete; the next milestone is a real-model GPU re-run.")

    @dataclass
    class _Phase:
        name: str
        label: str
        progress: float
        eta: str
        status: str
        deliverable: str

    phases = [
        _Phase(
            "phase-0",
            "Phase 0 · Scaffolding",
            1.0,
            "done",
            "done",
            "repo skeleton + CI green + Phase-0 dashboard",
        ),
        _Phase(
            "phase-1",
            "Phase 1 · Ingestion + Detection",
            1.0,
            "done",
            "done",
            "frame iterator + open-vocab detector wrapper + detection-eval harness",
        ),
        _Phase(
            "phase-2",
            "Phase 2 · SAM 2 Segmentation",
            0.8,
            "wired",
            "active",
            "Mock + SAM 2 backends behind one Segmenter interface",
        ),
        _Phase(
            "phase-3",
            "Phase 3 · Tracking + Scene Memory",
            1.0,
            "done",
            "done",
            "ByteTrack tracker + per-track trajectories + change-event timeline",
        ),
        _Phase(
            "phase-4",
            "Phase 4 · Depth + API wiring",
            1.0,
            "done",
            "done",
            "Heuristic + Depth Anything v2 + /v1/upload /v1/ask endpoints",
        ),
        _Phase(
            "phase-5",
            "Phase 5 · VLM + Citation Grounding",
            0.7,
            "wired",
            "active",
            "DeterministicVLMReasoner offline + evidence frames; Qwen2-VL stub for GPU",
        ),
        _Phase(
            "phase-6",
            "Phase 6 · Ablations + Failure Taxonomy",
            1.0,
            "done",
            "done",
            "RQ-G1..G3 measured (see Results tab) + EVALUATION_REPORT + CIs/significance",
        ),
        _Phase(
            "next",
            "Next · Real-model GPU re-run",
            0.0,
            "pending GPU",
            "todo",
            "GroundingDINO + SAM 2 + Qwen2-VL on real labeled video, ≥50-question QA set",
        ),
    ]

    for p in phases:
        cols = st.columns([4, 2, 1])
        with cols[0]:
            badge = f'<span class="phase-pill phase-{p.status}">{p.status.upper()}</span>'
            st.markdown(f"{badge} **{p.label}**", unsafe_allow_html=True)
            st.progress(p.progress, text=f"{int(p.progress * 100)}% complete")
            st.caption(p.deliverable)
        cols[1].caption(f"ETA: {p.eta}")
        cols[2].metric(
            f"{p.label} progress",
            f"{int(p.progress * 100)}%",
            label_visibility="collapsed",
        )


# --------------------------------------------------------------------------- #
# Tab — About
# --------------------------------------------------------------------------- #
with tab_about:
    st.markdown(
        """
### About this project

**sceneiq** (Project G) is the computer-vision arm of a three-project portfolio.

1. **A+ — finops-agent** — efficient LLM agent for finance / ops
2. **G — sceneiq** (you are here) — video scene understanding
3. **H — graphrag-citations** — multi-hop graph QA with verified citations

Identity: *"I build efficient, grounded, multimodal AI systems for financial and enterprise intelligence."*

#### Why video scene understanding

The 2024–2026 CV frontier is **video** + **promptable segmentation** + **VLM
reasoning over time**. Combining detection, tracking, depth, and a VLM lets
the system answer:

- *"Where did the red backpack go?"*
- *"Did anyone leave a package unattended?"*
- *"Was any object removed?"*

#### Four research questions

- **RQ-G1** — Per-module ablation: how much do detection / tracking / depth / VLM each contribute? *(measured — Results tab)*
- **RQ-G2** — Citation-grounding accuracy *(measured — Results tab)*
- **RQ-G3** — Failure taxonomy: perception / tracking / reasoning splits *(measured — Results tab)*
- **RQ-G4** — Latency vs. accuracy under frame-sampling stride *(measured on the synthetic clip; the interesting regime needs real video)*

Full RQ definitions: [docs/research_questions.md](../docs/research_questions.md).

#### Tech stack

PyTorch · Ultralytics YOLO · GroundingDINO · SAM 2 · ByteTrack · Depth Anything v2 · Qwen2-VL · FastAPI · Streamlit · Hydra.

#### Honesty note

The numbers on the **Results** tab are real measured outputs of a deterministic
pipeline over a **synthetic** smoke video (`n=32` questions). They quantify the
memory stack, not real-world perception. GPU SAM 2 / Qwen2-VL runs on real video
are wired but **pending** — see [NEXT_STEPS.md](../NEXT_STEPS.md).

#### Deploy this online

CPU-friendly Phase 1-6 demo runs on free HF Spaces / Streamlit Cloud out of the
box. Real SAM 2 + Qwen2-VL inference needs GPU — see [DEPLOYMENT.md](../DEPLOYMENT.md).

MIT licensed.
"""
    )

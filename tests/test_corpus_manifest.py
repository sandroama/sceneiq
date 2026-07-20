"""Real-video corpus manifest validation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from sceneiq.cli.validate_corpus import main
from sceneiq.data.corpus_manifest import CorpusManifest, load_manifest, manifest_stats


def _manifest(sha256: str = "0" * 64) -> dict:
    return {
        "schema_version": "1.0",
        "corpus_name": "fixture",
        "created_at": "2026-07-15",
        "clips": [
            {
                "clip_id": "clip-1",
                "path": "clip.mp4",
                "sha256": sha256,
                "license": "owned",
                "owned_recording": True,
                "consent_recorded": True,
                "fps": 30,
                "n_frames": 60,
            }
        ],
        "questions": [
            {
                "question_id": "q-1",
                "clip_id": "clip-1",
                "question": "Where did the box go?",
                "category": "trajectory",
                "gold_substrings": ["box"],
                "evidence_windows": [{"start_frame": 10, "end_frame": 20}],
                "annotators": ["ann-a", "ann-b"],
                "adjudicated": True,
            }
        ],
    }


def test_manifest_stats_capture_annotation_readiness():
    stats = manifest_stats(CorpusManifest.model_validate(_manifest()))
    assert stats["n_questions"] == 1
    assert stats["evidence_annotation_rate"] == 1.0
    assert stats["double_annotation_rate"] == 1.0


def test_manifest_rejects_out_of_bounds_evidence():
    raw = _manifest()
    raw["questions"][0]["evidence_windows"][0]["end_frame"] = 60
    with pytest.raises(ValidationError, match="exceeds clip frames"):
        CorpusManifest.model_validate(raw)


def test_manifest_rejects_unconsented_owned_video():
    raw = _manifest()
    raw["clips"][0]["consent_recorded"] = False
    with pytest.raises(ValidationError, match="consent_recorded"):
        CorpusManifest.model_validate(raw)


def test_media_verification_detects_hash_mismatch(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video fixture")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(_manifest()))
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_manifest(manifest_path, verify_media=True)

    raw = _manifest(hashlib.sha256(media.read_bytes()).hexdigest())
    manifest_path.write_text(json.dumps(raw))
    assert load_manifest(manifest_path, verify_media=True).clips[0].clip_id == "clip-1"


def test_validate_cli_prints_stats(tmp_path, capsys):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest()))
    assert main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["n_clips"] == 1


def test_shipped_template_is_schema_valid():
    # docs/qa_corpus_template.json is the copy-me starting point for Lane A;
    # schema-only check (placeholder hashes, so no --verify-media here).
    template = Path(__file__).parent.parent / "docs" / "qa_corpus_template.json"
    manifest = load_manifest(template)
    stats = manifest_stats(manifest)
    assert stats["schema_version"] == "1.0"
    assert stats["n_clips"] == 2
    assert stats["n_questions"] == 3

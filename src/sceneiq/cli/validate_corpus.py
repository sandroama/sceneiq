"""Validate a SceneIQ real-video corpus manifest and report readiness."""

from __future__ import annotations

import argparse
from pathlib import Path

from sceneiq.data.corpus_manifest import load_manifest, stats_json


def build_parser() -> argparse.ArgumentParser:
    """Build the corpus-validation argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--verify-media",
        action="store_true",
        help="check media existence and SHA-256 hashes",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate one manifest and print deterministic corpus statistics."""
    args = build_parser().parse_args(argv)
    print(stats_json(load_manifest(args.manifest, verify_media=args.verify_media)), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export `papers/jsc_edge_deployment/` as a standalone Overleaf revision project and ZIP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.jsc_overleaf_export import JSCOverleafExporter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "papers" / "jsc_edge_deployment",
        help="Source JoS manuscript directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/home/nacho/projects/jsc-edge-deployment-revision"),
        help="Destination standalone Overleaf project directory.",
    )
    parser.add_argument(
        "--zip",
        dest="zip_path",
        type=Path,
        default=Path("/home/nacho/projects/jsc-edge-deployment-revision.zip"),
        help="Destination ZIP archive ready for Overleaf upload.",
    )
    args = parser.parse_args()

    exporter = JSCOverleafExporter(source_dir=args.source)
    result = exporter.export(output_dir=args.output, zip_path=args.zip_path)
    print(f"Exported JoS Overleaf project to: {result.output_dir}")
    if result.zip_path is not None:
        print(f"Created Overleaf upload archive: {result.zip_path}")
    print(f"Referenced figures copied: {result.n_figures}")
    if not result.passed:
        print("Validation errors:")
        for err in result.errors:
            print(f" - {err}")
        return 1
    print("JoS Overleaf validation PASSED (0 errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

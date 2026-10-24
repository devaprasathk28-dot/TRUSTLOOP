"""TRUSTLOOP Evaluation Evidence Verification Command (Step 4.4).

Usage:
    .venv\\Scripts\\python.exe app/verify_evidence.py [--manifest evaluation/manifest.json] [--full-rerun]

Validates:
1. Manifest JSON schema, Git source revision, and working-tree cleanliness status.
2. SHA-256 cryptographic hashes of all generated evidence artifacts.
3. Scenario/trial/sample count reconciliations (5 scenarios, 25 trials, 500 samples).
4. Scenario coverage (all 5 scenarios present).
5. Normal baseline metric semantics (non_normal_alert_rate vs confirmed_fault_false_positive_rate).
6. Consistent decimal storage for ratio metrics in [0.0, 1.0].
7. Dual-scope deterministic fingerprints:
   - Decision-level equivalence (500 decisions, scores, and primary diagnostic reasons).
   - Complete raw-record equivalence (500 complete raw sensor inputs, validity flags, and engine states).
8. (Optional) Full deterministic rerun with seed 42 to verify 100% reproduction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evidence import verify_evidence


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TRUSTLOOP Evaluation Reproducibility & Evidence Verification"
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="evaluation/manifest.json",
        help="Path to evaluation/manifest.json (default: evaluation/manifest.json)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Directory containing artifacts (default: directory of manifest)",
    )
    parser.add_argument(
        "--full-rerun",
        action="store_true",
        help="Execute an isolated deterministic rerun with seed 42 and verify identical fingerprint",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else manifest_path.parent

    print("=" * 72)
    print(" TRUSTLOOP Reliability Evaluation — Evidence Verification (Step 4.3)")
    print("=" * 72)
    print(f"Manifest:       {manifest_path}")
    print(f"Artifacts Dir:  {artifacts_dir}")
    print(f"Full Rerun:     {'Enabled' if args.full_rerun else 'Disabled (Static & Fingerprint check only)'}")
    print("-" * 72)

    result = verify_evidence(
        manifest_path=manifest_path,
        artifacts_dir=artifacts_dir,
        verify_deterministic_rerun=args.full_rerun,
    )

    print("\n[Passed Checks]")
    for check in result.checks_passed:
        print(f"  [PASS] {check}")

    if result.warnings:
        print("\n[Methodological Notices & Warnings]")
        for w in result.warnings:
            print(f"  [NOTE] {w}")

    if result.errors:
        print("\n[Verification Failures]")
        for err in result.errors:
            print(f"  [FAIL] {err}")
        print("\n" + "=" * 72)
        print(" VERIFICATION RESULT: FAILED (Artifact or Manifest Invariant Violated)")
        print("=" * 72)
        return 1

    print("\n" + "=" * 72)
    print(" VERIFICATION RESULT: PASSED (All Artifacts & Invariants Verified)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())

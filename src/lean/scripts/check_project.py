"""Run StandingWave checks sequentially from the Lean project root."""
import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def duration(seconds):
    minutes, ms = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{ms // 1000:02}.{ms % 1000:03}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true",
                        help="Also print the original per-declaration axiom reports")
    args = parser.parse_args()
    checks = [
        ("Module approval and dependency map",
         [sys.executable, "scripts/lean_dependencies.py", "--check"]),
        ("Dependency regression tests", [sys.executable, "scripts/test_lean_dependencies.py"]),
        ("Axiom auditor regression tests", [sys.executable, "scripts/test_axiom_audit.py"]),
        ("Library build", ["lake", "build"]),
        ("Public interface examples", ["lake", "env", "lean", "Verification.lean"]),
        ("Project axiom audit", ["lake", "env", "lean", "scripts/DiscoverAxioms.lean"]),
    ]
    if args.reference:
        checks.append(("Reference reports", ["lake", "env", "lean", "AxiomAudit.lean"]))

    timings = []
    started = perf_counter()
    try:
        return run_checks(checks, timings)
    finally:
        total = perf_counter() - started
        print("\nElapsed time (hh:mm:ss.mmm)")
        for label, elapsed in timings:
            print(f"  {label:<36} {duration(elapsed)}")
        print(f"  {'Total':<36} {duration(total)}", flush=True)


def run_checks(checks, timings):
    for index, (label, command) in enumerate(checks, 1):
        print(f"\n[{index}/{len(checks)}] {label}", flush=True)
        start = perf_counter()
        try:
            result = subprocess.run(command, cwd=ROOT)
        except OSError as exc:
            print(f"Cannot run {label}: {exc}", file=sys.stderr)
            return 1
        finally:
            timings.append((label, perf_counter() - start))
        if result.returncode:
            print(f"Failed: {label} (exit {result.returncode})", file=sys.stderr)
            return result.returncode
    print("\nAll StandingWave checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

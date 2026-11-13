"""Check that every reference formalization in the benchmark compiles."""

import json
import sys
import time
from pathlib import Path

from src.checker import check

BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "statements.json"
PREAMBLE = "import Mathlib\n\n"


def main():
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        statements = json.load(f)

    failures = 0
    for entry in statements:
        start = time.time()
        # Benchmark statements end in `sorry`, so allow it here
        success, errors = check(PREAMBLE + entry["reference_lean"], allow_sorry=True)
        elapsed = time.time() - start
        status = "ok  " if success else "FAIL"
        print(f"{status} {entry['id']} ({elapsed:.1f}s)")
        if not success:
            failures += 1
            for error in errors:
                print(f"     {error}")

    print(f"\n{len(statements) - failures}/{len(statements)} references compile")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
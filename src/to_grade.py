"""Show (and optionally record grades for) the results that still need grading."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = ROOT / "benchmark" / "statements.json"

# One keystroke per relation. `faithful` is derived from the relation, following
# reports/GRADING.md: equivalent or stronger means faithful, weaker or different does not.
RELATIONS = {"e": "equivalent", "s": "stronger", "w": "weaker", "d": "different"}


def load_grading_notes():
    """Map each benchmark id to its grading note, so the note can be shown while grading."""
    with open(BENCHMARK_PATH, encoding="utf-8") as f:
        return {e["id"]: e.get("notes", "") for e in json.load(f)}


def needs_grade(r):
    """Compiles, is the first occurrence of its code, and has no grade yet."""
    return (
        r.get("lean_code") is not None
        and r.get("compiles")
        and r.get("duplicate_of") is None
        and r.get("faithful") is None
    )


def save(records, path):
    """Rewrite the file atomically, so quitting mid-write can't corrupt it."""
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def show(r, position, total, records, notes):
    # How many other samples produced exactly this code? Duplicates point at the
    # sample_index of their first occurrence, so count the ones that point at this one.
    twins = sum(
        1 for o in records
        if o["id"] == r["id"] and o.get("duplicate_of") == r.get("sample_index", 0)
    )
    print("=" * 78)
    print(f"[{position}/{total}] {r['id']}  (tier {r['tier']}, sample {r.get('sample_index', 0)})"
          + (f"  also produced by {twins} other sample(s)" if twins else ""))
    print("-" * 78)
    print("ENGLISH:\n  " + r["natural_language"])
    print("\nMODEL:\n  " + r["lean_code"].strip().replace("\n", "\n  "))
    print("\nREFERENCE:\n  " + r["reference_lean"].strip().replace("\n", "\n  "))
    if notes.get(r["id"]):
        print("\nGRADING NOTE:\n  " + notes[r["id"]])
    print()


def grade_interactively(r):
    """Ask for a relation, harmless-specialization flag, and notes. Returns False to quit."""
    while True:
        choice = input("relation: [e]quivalent [s]tronger [w]eaker [d]ifferent | [k] skip [q] quit > ")
        choice = choice.strip().lower()
        if choice == "q":
            return False
        if choice == "k":
            return True
        if choice in RELATIONS:
            break
        print("  not a valid choice")

    relation = RELATIONS[choice]
    r["relation"] = relation
    r["faithful"] = relation in ("equivalent", "stronger")
    if relation == "weaker":
        answer = input("harmless specialization (e.g. a fixed universe level)? [y/N] > ")
        if answer.strip().lower() == "y":
            r["harmless_specialization"] = True
    note = input("notes (Enter to skip) > ").strip()
    r["notes"] = note or None
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="path to a results file")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="record grades as you go, saving after each one")
    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as f:
        records = json.load(f)
    notes = load_grading_notes()

    todo = [r for r in records if needs_grade(r)]
    skipped_fail = sum(1 for r in records if r.get("lean_code") is not None and not r.get("compiles"))
    skipped_dup = sum(1 for r in records if r.get("duplicate_of") is not None)
    print(f"{len(todo)} to grade | {skipped_dup} duplicates and {skipped_fail} non-compiling samples skipped\n")

    try:
        for position, r in enumerate(todo, start=1):
            show(r, position, len(todo), records, notes)
            if args.interactive:
                if not grade_interactively(r):
                    break
                save(records, args.path)  # saved after every grade
    except (KeyboardInterrupt, EOFError):
        print("\nstopped; grades entered so far are already saved")

    if args.interactive:
        remaining = sum(1 for r in records if needs_grade(r))
        print(f"\n{remaining} still ungraded")


if __name__ == "__main__":
    main()
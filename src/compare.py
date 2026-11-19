"""Compare two graded results files side by side."""

import argparse
import json

from src.formalize import normalize_code
from src.summarize import is_lenient, is_strict, prepare, rate


def load(path):
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    usable, _ = prepare(records)
    by_id = {}
    for r in usable:
        by_id.setdefault(r["id"], []).append(r)
    label = ", ".join(sorted({r.get("prompt_variant", "baseline") for r in usable}))
    return usable, by_id, label


def count(rs, predicate):
    graded = [r for r in rs if r["faithful"] is not None]
    return f"{sum(predicate(r) for r in graded)}/{len(graded)}"


def distinct(rs):
    return len({normalize_code(r["lean_code"]) for r in rs})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file_a")
    parser.add_argument("file_b")
    args = parser.parse_args()

    usable_a, by_id_a, label_a = load(args.file_a)
    usable_b, by_id_b, label_b = load(args.file_b)
    graded_a = [r for r in usable_a if r["faithful"] is not None]
    graded_b = [r for r in usable_b if r["faithful"] is not None]

    print(f"A = {label_a} ({args.file_a})")
    print(f"B = {label_b} ({args.file_b})\n")

    def line(name, a, b):
        print(f"{name:<30}{a:>10}{b:>10}")

    line("", "A", "B")
    line("samples", len(usable_a), len(usable_b))
    line("compile rate", f"{rate(usable_a, lambda r: r['compiles']):.1%}",
         f"{rate(usable_b, lambda r: r['compiles']):.1%}")
    line("strict faithful rate", f"{rate(graded_a, is_strict):.1%}", f"{rate(graded_b, is_strict):.1%}")
    line("lenient faithful rate", f"{rate(graded_a, is_lenient):.1%}", f"{rate(graded_b, is_lenient):.1%}")
    line("'weaker' samples", sum(r.get("relation") == "weaker" for r in graded_a),
         sum(r.get("relation") == "weaker" for r in graded_b))
    line("'different' samples", sum(r.get("relation") == "different" for r in graded_a),
         sum(r.get("relation") == "different" for r in graded_b))

    header = (f"\n{'statement':<34}{'strict A':>9}{'strict B':>9}{'lenient A':>10}"
              f"{'lenient B':>10}{'distinct A':>11}{'distinct B':>11}")
    print(header)
    ids = list(by_id_a) + [s for s in by_id_b if s not in by_id_a]
    for sid in ids:
        ra, rb = by_id_a.get(sid, []), by_id_b.get(sid, [])
        print(f"{sid:<34}{count(ra, is_strict):>9}{count(rb, is_strict):>9}"
              f"{count(ra, is_lenient):>10}{count(rb, is_lenient):>10}"
              f"{distinct(ra):>11}{distinct(rb):>11}")


if __name__ == "__main__":
    main()
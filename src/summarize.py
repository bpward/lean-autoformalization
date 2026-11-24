"""Summarize a graded results file: faithful rates, per-statement consistency, pass@k."""

import argparse
import json
from collections import Counter
from math import comb

from src.formalize import normalize_code


def pass_at_k(n, c, k):
    """Chance that at least one of k samples (drawn from n, of which c are correct) is correct."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def is_strict(r):
    return r["faithful"] is True


def is_lenient(r):
    return r["faithful"] is True or bool(r.get("harmless_specialization"))


def rate(records, predicate):
    return sum(predicate(r) for r in records) / len(records) if records else 0.0


def prepare(records):
    """Drop API errors, copy grades onto identical formalizations, auto-grade non-compiling ones."""
    usable = [r for r in records if r.get("lean_code") is not None]
    api_errors = len(records) - len(usable)

    graded = {}
    for r in usable:
        key = (r["id"], normalize_code(r["lean_code"]))
        if r.get("faithful") is not None and key not in graded:
            graded[key] = r

    for r in usable:
        if r.get("faithful") is not None:
            continue
        source = graded.get((r["id"], normalize_code(r["lean_code"])))
        if source:
            for field in ("faithful", "relation", "harmless_specialization", "notes"):
                r[field] = source.get(field)
        elif not r["compiles"]:
            r["faithful"] = False
            r["notes"] = r.get("notes") or "does not compile"
    return usable, api_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="path to a graded results file")
    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as f:
        records = json.load(f)
    usable, api_errors = prepare(records)

    models = sorted({r["model"] for r in usable})
    temps = sorted({str(r.get("temperature")) for r in usable})
    by_id = {}
    for r in usable:
        by_id.setdefault(r["id"], []).append(r)

    print(f"file: {args.path}")
    print(f"model(s): {', '.join(models)} | temperature: {', '.join(temps)} (None = API default)")
    variants = sorted({r.get("prompt_variant", "baseline") for r in usable})
    print(f"prompt variant(s): {', '.join(variants)}")
    print(f"statements: {len(by_id)} | samples recorded: {len(usable)} | API errors: {api_errors}")
    print(f"compile rate: {rate(usable, lambda r: r['compiles']):.1%}")
    
    repaired = [r for r in usable if r.get("repair_rounds", 0) > 0]
    if repaired:
        print(f"repaired samples: {len(repaired)} "
              f"(rounds: {dict(Counter(r['repair_rounds'] for r in repaired))})")
        print(f"compile after repair: {sum(r['compiles'] for r in repaired)}/{len(repaired)}")
        graded_rep = [r for r in repaired if r['faithful'] is not None]
        if graded_rep:
            print(f"strictly faithful after repair: {sum(is_strict(r) for r in graded_rep)}/{len(graded_rep)}")

    ungraded = [r for r in usable if r["faithful"] is None]
    if ungraded:
        ids = sorted({r["id"] for r in ungraded})
        print(f"\nWARNING: {len(ungraded)} samples are still ungraded: {', '.join(ids)}")
        print("Rates below cover graded samples only, and pass@k is skipped.")
    graded = [r for r in usable if r["faithful"] is not None]

    print(f"\nstrict faithful rate:  {rate(graded, is_strict):.1%}")
    print(f"lenient faithful rate: {rate(graded, is_lenient):.1%} (counts harmless specializations)")

    print("\nby tier (strict):")
    for tier in sorted({r["tier"] for r in graded}):
        rs = [r for r in graded if r["tier"] == tier]
        print(f"  tier {tier}: {rate(rs, is_strict):.1%} of {len(rs)} samples")

    print("\nby relation:")
    for relation, count in Counter(r.get("relation") or "n/a" for r in graded).most_common():
        print(f"  {relation}: {count}")

    print("\nper statement (strict / lenient):")
    for sid, rs in by_id.items():
        rs_graded = [r for r in rs if r["faithful"] is not None]
        n = len(rs_graded)
        strict = sum(is_strict(r) for r in rs_graded)
        lenient = sum(is_lenient(r) for r in rs_graded)
        print(f"  {sid:<35} tier {rs[0]['tier']}  {strict}/{n}  {lenient}/{n}")

    if not ungraded and by_id:
        kmax = min(len(rs) for rs in by_id.values())
        print("\npass@k (mean over statements):")
        for k in range(1, kmax + 1):
            strict_vals = [pass_at_k(len(rs), sum(is_strict(r) for r in rs), k) for rs in by_id.values()]
            lenient_vals = [pass_at_k(len(rs), sum(is_lenient(r) for r in rs), k) for rs in by_id.values()]
            print(f"  k={k}: strict {sum(strict_vals) / len(strict_vals):.1%}"
                  f" | lenient {sum(lenient_vals) / len(lenient_vals):.1%}")

    failures = [r for r in graded if not is_strict(r)]
    if failures:
        print("\nnot strictly faithful:")
        for r in failures:
            print(f"  {r['id']} #{r.get('sample_index', 0)} [{r.get('relation') or 'n/a'}]: {r.get('notes') or ''}")

    tokens_in = sum(r.get("input_tokens", 0) for r in usable)
    tokens_out = sum(r.get("output_tokens", 0) for r in usable)
    print(f"\ntokens: {tokens_in} in, {tokens_out} out")


if __name__ == "__main__":
    main()
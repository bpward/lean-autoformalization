"""Pool graded candidates from several runs into an evaluation set for the reranker."""

import argparse
import json
from pathlib import Path

from src.formalize import normalize_code
from src.summarize import prepare

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "eval_pool.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="graded results files to pool")
    parser.add_argument("--out", default=str(OUT_PATH), help="where to save the pool")
    args = parser.parse_args()

    pool = {}  # statement id -> {"english", "tier", "candidates": {normalized code -> candidate}}
    ungraded = conflicts = 0
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        usable, _ = prepare(records)
        for r in usable:
            if not r["compiles"]:
                continue  # a compile check runs before any reranker, so these never reach it
            if r["faithful"] is None:
                ungraded += 1
                continue
            entry = pool.setdefault(r["id"], {
                "english": r["natural_language"], "tier": r["tier"], "candidates": {}})
            key = normalize_code(r["lean_code"])
            cand = entry["candidates"].setdefault(key, {
                "lean": r["lean_code"].strip(), "faithful": r["faithful"],
                "relation": r.get("relation"), "count": 0})
            if cand["faithful"] != r["faithful"]:
                conflicts += 1  # same code graded differently: keep the first grade, flag it
            cand["count"] += 1

    if ungraded:
        print(f"WARNING: {ungraded} compiling samples are ungraded and were skipped")
    if conflicts:
        print(f"WARNING: {conflicts} samples disagree with an earlier grade for identical code")

    stmts = []
    for sid, e in pool.items():
        cands = list(e["candidates"].values())
        stmts.append({"id": sid, "english": e["english"], "tier": e["tier"], "candidates": cands})

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    def pct(xs):
        return f"{mean(xs):.1%}" if xs else "n/a"

    def sample_acc(cs):  # pick one raw sample at random (what the pipeline does today)
        return sum(c["count"] * c["faithful"] for c in cs) / sum(c["count"] for c in cs)

    def distinct_acc(cs):  # pick one distinct formalization uniformly at random
        return mean([c["faithful"] for c in cs])

    def vote_acc(cs):  # pick the most frequent formalization; average over ties
        top = max(c["count"] for c in cs)
        return mean([c["faithful"] for c in cs if c["count"] == top])

    mixed = [s for s in stmts if 0 < sum(c["faithful"] for c in s["candidates"]) < len(s["candidates"])]

    print(f"\n{'statement':<34}{'distinct':>9}{'faithful':>9}{'samples':>9}")
    for s in stmts:
        cs = s["candidates"]
        print(f"{s['id']:<34}{len(cs):>9}{sum(c['faithful'] for c in cs):>9}"
              f"{sum(c['count'] for c in cs):>9}")

    print(f"\nstatements: {len(stmts)} | with a mix of faithful and unfaithful candidates: {len(mixed)}")
    print(f"statements with at least one faithful candidate (oracle top-1): "
          f"{mean([any(c['faithful'] for c in s['candidates']) for s in stmts]):.1%}")
    for name, fn in [("single raw sample", sample_acc), ("uniform over distinct", distinct_acc),
                     ("majority vote", vote_acc)]:
        print(f"{name:<24} all: {pct([fn(s['candidates']) for s in stmts])}"
              f" | mixed only: {pct([fn(s['candidates']) for s in mixed])}")

    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stmts, f, ensure_ascii=False, indent=2)
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()
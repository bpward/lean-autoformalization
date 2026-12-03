"""Build the retrieval corpus and train/val/test pairs from the Lean dump.

Input:  data/mathlib_decls.jsonl   (from scripts/DumpDecls.lean, left raw)
Output: data/retrieval/corpus.jsonl        every declaration (what we search over)
        data/retrieval/pairs_{train,val,test}.jsonl   docstring -> declaration
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

DECLS_PATH = Path("data/mathlib_decls.jsonl")
OUT_DIR = Path("data/retrieval")

# Meta-programming code, not mathematics; noise for this task. Adjust as needed.
EXCLUDE_PREFIXES = ("Mathlib.Tactic", "Mathlib.Lean", "Mathlib.Util", "Mathlib.Meta")

MIN_DOC_WORDS = 4
MAX_DOC_WORDS = 80

# "Foo.bar.{u_1, u_2} {α : ...}" -> "Foo.bar {α : ...}"
UNIVERSE_RE = re.compile(r"^(\S+?)\.\{[^{}]*\}")


def clean_sig(sig):
    sig = UNIVERSE_RE.sub(r"\1", sig, count=1)
    sig = sig.replace("_root_.", "")
    return " ".join(sig.split())


def clean_doc(doc):
    """Return a normalized docstring, or None if it isn't usable as a query."""
    if not doc:
        return None
    doc = " ".join(doc.split())
    if doc.lower().startswith(("**alias**", "alias of")):
        return None
    if not (MIN_DOC_WORDS <= len(doc.split()) <= MAX_DOC_WORDS):
        return None
    return doc

def _name_pattern(name):
    short = name.split(".")[-1]
    return re.compile(r"(?<![\w'])" + re.escape(short) + r"(?![\w'])")


def mentions_name(name, doc):
    """True if the declaration's short name appears as a whole identifier in doc."""
    return _name_pattern(name).search(doc) is not None


def mask_name(name, doc):
    """Replace whole-identifier occurrences of the name with a placeholder."""
    return _name_pattern(name).sub("[NAME]", doc)


def load_decls(path):
    seen = set()
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["name"] in seen:
                continue
            seen.add(r["name"])
            if r["module"].startswith(EXCLUDE_PREFIXES):
                continue
            r["sig"] = clean_sig(r["sig"])
            recs.append(r)
    return recs


def split_of(module, depth, val_pct, test_pct):
    """Deterministic split by module group, e.g. Mathlib.Algebra.Group.*"""
    group = ".".join(module.split(".")[:depth])
    h = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    if h < test_pct:
        return "test"
    if h < test_pct + val_pct:
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decls", default=str(DECLS_PATH))
    ap.add_argument("--depth", type=int, default=3,
                    help="module-name components used to group the split")
    ap.add_argument("--val-pct", type=int, default=5)
    ap.add_argument("--test-pct", type=int, default=10)
    args = ap.parse_args()

    recs = load_decls(args.decls)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pair_files = {s: open(OUT_DIR / f"pairs_{s}.jsonl", "w", encoding="utf-8")
                  for s in ("train", "val", "test")}
    kinds = Counter()
    pair_counts = Counter()
    pair_kinds = Counter()
    n_flagged = n_masked = n_dropped = 0

    with open(OUT_DIR / "corpus.jsonl", "w", encoding="utf-8") as corpus:
        for i, r in enumerate(recs):
            split = split_of(r["module"], args.depth, args.val_pct, args.test_pct)
            doc = clean_doc(r.get("doc"))

            # Name-in-docstring policy: mask it in train, drop the pair from
            # val/test so evaluation measures matching on meaning.
            flagged = doc is not None and mentions_name(r["name"], doc)
            if flagged:
                n_flagged += 1
                if split == "train":
                    doc = mask_name(r["name"], doc)
                    n_masked += 1
                else:
                    doc = None
                    n_dropped += 1

            kinds[r["kind"]] += 1
            corpus.write(json.dumps({
                "id": i, "name": r["name"], "kind": r["kind"],
                "module": r["module"], "split": split,
                "text": r["sig"], "has_pair": doc is not None,
            }, ensure_ascii=False) + "\n")

            if doc is None:
                continue

            pair_counts[split] += 1
            pair_kinds[r["kind"]] += 1
            pair_files[split].write(json.dumps({
                "corpus_id": i, "name": r["name"], "kind": r["kind"],
                "module": r["module"], "query": doc, "text": r["sig"],
                "name_masked": flagged,
            }, ensure_ascii=False) + "\n")

    for f in pair_files.values():
        f.close()

    n_pairs = sum(pair_counts.values())
    print(f"corpus: {len(recs)} declarations")
    for k, n in kinds.most_common():
        print(f"  {k:10s} {n:7d}")
    print(f"pairs:  {n_pairs} with a usable docstring")
    for s in ("train", "val", "test"):
        print(f"  {s:6s} {pair_counts[s]:7d}")
    print("pair kinds:", dict(pair_kinds))
    print(f"name in docstring: {n_flagged} pairs "
          f"({n_masked} masked in train, {n_dropped} dropped from val/test)")


if __name__ == "__main__":
    main()
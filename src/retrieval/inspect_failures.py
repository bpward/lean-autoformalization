"""Print BM25 failures so we can see WHY they fail.

Run:  python3 -m src.retrieval.inspect_failures --kind def --n 8
"""
import argparse
import random

import numpy as np

from .bm25 import BM25
from .evaluate import load_corpus, load_pairs, rank_of_gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--kind", default="def")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-rank", type=int, default=100,
                    help="only show queries where gold ranked worse than this")
    args = ap.parse_args()

    corpus = load_corpus()
    pairs = [p for p in load_pairs(args.split) if p["kind"] == args.kind]
    bm25 = BM25([c["text"] for c in corpus])

    random.seed(0)
    random.shuffle(pairs)
    shown = 0
    for p in pairs:
        s = bm25.scores(p["query"])
        rank = rank_of_gold(s, p["corpus_id"])
        if rank <= args.min_rank:
            continue
        print(f"QUERY: {p['query']}")
        print(f"GOLD (rank {rank}): {p['text'][:300]}")
        for j in np.argsort(-s)[:3]:
            print(f"  top: {corpus[j]['text'][:200]}")
        print()
        shown += 1
        if shown >= args.n:
            break


if __name__ == "__main__":
    main()
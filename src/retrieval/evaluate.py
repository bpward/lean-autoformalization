"""Evaluation for retrieval: works with any ranker.

A ranker is a function  score_fn(query: str) -> np.ndarray  giving one score per
corpus declaration (higher = better). BM25 provides one now; the neural model
will provide one later (embed the query, dot product with all declaration
embeddings). Same evaluation code for both.

Three views of "did it find the right thing", all computed in one pass:
  exact   the gold declaration itself
  member  the gold declaration, or any declaration inside its namespace
          (gold SchwartzMap counts SchwartzMap.decay)
  module  any declaration from the same Mathlib file as the gold declaration
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/retrieval")
NOT_FOUND = 10**9   # "no hit within the top max_k"


def load_corpus():
    with open(DATA_DIR / "corpus.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_pairs(split):
    with open(DATA_DIR / f"pairs_{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def rank_of_gold(scores, gold):
    """1-based rank of the gold declaration.

    Ties count against us: gold is placed AFTER every declaration with an equal
    score. (`equal` includes gold itself.) Otherwise a query whose words match
    nothing would give every declaration score 0 and gold would look like rank 1.
    """
    g = scores[gold]
    return int((scores > g).sum() + (scores == g).sum())


def top_k_indices(scores, k):
    """Indices of the k highest scores, best first."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


def evaluate(score_fn, pairs, corpus, max_k=100):
    """For every query, the rank at which each kind of hit first appears.

    Returns {"exact": array, "member": array, "module": array}. A value of
    NOT_FOUND means no hit in the top max_k. member and module are never worse
    than exact, because the gold declaration counts as a hit for both.
    """
    names = [c["name"] for c in corpus]
    module_ids = {}
    module_id = np.array([module_ids.setdefault(c["module"], len(module_ids))
                          for c in corpus])

    exact, member, module = [], [], []
    for p in pairs:
        s = score_fn(p["query"])
        gold = p["corpus_id"]
        gold_rank = rank_of_gold(s, gold)
        exact.append(gold_rank)

        top = top_k_indices(s, max_k)

        gold_name = names[gold]
        prefix = gold_name + "."
        member_pos = NOT_FOUND
        for pos, j in enumerate(top, start=1):
            if names[j] == gold_name or names[j].startswith(prefix):
                member_pos = pos
                break
        member.append(min(member_pos, gold_rank))

        same = np.nonzero(module_id[top] == module_id[gold])[0]
        module_pos = int(same[0]) + 1 if len(same) else NOT_FOUND
        module.append(min(module_pos, gold_rank))

    return {"exact": np.array(exact), "member": np.array(member),
            "module": np.array(module)}


def summarize(results, pairs, ks=(1, 5, 10, 50, 100)):
    kinds = np.array([p["kind"] for p in pairs])
    rows = (("exact", "exact"),
            ("gold or inside its namespace", "member"),
            ("same module as gold", "module"))

    def block(label, mask):
        print(f"{label} ({int(mask.sum())} queries)")
        for title, key in rows:
            rs = results[key][mask]
            parts = "  ".join(f"@{k}={100 * (rs <= k).mean():5.1f}%" for k in ks)
            extra = f"  MRR={(1.0 / rs).mean():.3f}" if key == "exact" else ""
            print(f"  {title:30s} {parts}{extra}")

    block("all", np.ones(len(pairs), dtype=bool))
    order = defaultdict(int)
    for k in kinds:
        order[k] += 1
    for kind, _ in sorted(order.items(), key=lambda kv: -kv[1]):
        block(kind, kinds == kind)
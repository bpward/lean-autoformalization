"""Mine HARD NEGATIVES for training: for each training query, declarations that
a ranker scores highly but that are NOT the answer.

Why: so far the "wrong answers" in training are random other declarations in
the batch, which are easy to tell apart. The real retrieval task is separating
the right declaration from lookalikes (same area, similar words). Hard
negatives train exactly that.

Danger: some highly ranked "wrong" declarations are actually fine answers
(near-duplicates, the same statement in another namespace). Training the model
to push those away teaches it noise. Defenses implemented here:
  * exclude the gold declaration, its namespace members and its parent
    namespace (SchwartzMap vs SchwartzMap.decay)
  * exclude other golds of queries with identical text (shared docstrings)
  * exclude declarations whose text equals the gold's text
  * only use declarations from the TRAIN split (val/test stay unseen)
  * skip the top few remaining candidates (`--skip`): the most similar ones
    are the likeliest unlabeled duplicates; take the next `--pool` instead

Two sources of candidates:
  bm25    keyword matching (needs nothing else)
  neural  the trained model from round 1 (needs its cached embeddings)

Run:
  python3 -u -m src.retrieval.mine_negatives --run base64            # both
  python3 -u -m src.retrieval.mine_negatives --no-neural --limit 500  # quick test

Writes data/retrieval/hard_negatives_train.jsonl, one line per training pair:
  {"pair": <index in pairs_train.jsonl>, "bm25": [corpus ids], "neural": [...]}
and prints a few random examples to inspect by eye.
"""
import argparse
import json
import random
import re
import time

import numpy as np

from .bm25 import BM25
from .evaluate import DATA_DIR, load_corpus, load_pairs, top_k_indices

RAW_K = 150   # candidates fetched before filtering


def build_filter(corpus, pairs):
    """Returns ok(pair_index, corpus_id) -> bool."""
    names = [c["name"] for c in corpus]
    texts = [c["text"] for c in corpus]
    golds_of_query = {}
    for p in pairs:
        golds_of_query.setdefault(p["query"], set()).add(p["corpus_id"])

    def ok(pi, j):
        """True if declaration j is a safe negative for training pair pi (not a correct or near-correct answer)."""
        p = pairs[pi]
        g = p["corpus_id"]
        if j == g or j in golds_of_query[p["query"]]:
            return False
        gn, jn = names[g], names[j]
        if jn.startswith(gn + ".") or gn.startswith(jn + "."):
            return False
        if texts[j] == texts[g]:
            return False
        if p["kind"] != "theorem":
            # lemmas stated in terms of a definition are near-answers to its docstring
            short = gn.rsplit(".", 1)[-1]
            if re.search(rf"\b{re.escape(short)}\b", texts[j]):
                return False
        return True

    return ok


def pick(candidates, pi, ok, skip, pool):
    """First `skip` + `pool` candidates that pass the filter; drop the first
    `skip` of those."""
    kept = []
    for j in candidates:
        if ok(pi, int(j)):
            kept.append(int(j))
            if len(kept) == skip + pool:
                break
    return kept[skip:]


def bm25_negatives(corpus, pairs, allowed, ok, skip, pool):
    """BM25 over the train-split declarations only."""
    index = BM25([corpus[i]["text"] for i in allowed], mode="stem")
    allowed = np.array(allowed)
    out, started = [], time.time()
    for pi, p in enumerate(pairs):
        top = top_k_indices(index.scores(p["query"]), RAW_K)
        out.append(pick(allowed[top], pi, ok, skip, pool))
        if (pi + 1) % 5000 == 0:
            print(f"  bm25 {pi + 1}/{len(pairs)}  {time.time() - started:.0f}s")
    return out


def neural_negatives(corpus, pairs, allowed, ok, skip, pool, run, ckpt):
    """Nearest declarations under the round-1 model's embeddings."""
    import torch
    from .dataset import MAX_QUERY_LEN
    from .encode import encode_texts
    from .eval_neural import load_model
    from .tokenizer import load_tokenizer
    from .train import CHECKPOINT_DIR, pick_device

    tok, device = load_tokenizer(), pick_device()
    run_dir = CHECKPOINT_DIR / run
    model = load_model(run_dir / f"{ckpt}.pt", tok, device)
    doc_emb = torch.load(run_dir / f"corpus_emb_{ckpt}.pt", weights_only=True)
    allowed_t = torch.tensor(allowed)
    doc = doc_emb[allowed_t]
    print("embedding training queries...")
    q = encode_texts(model, tok, [p["query"] for p in pairs], MAX_QUERY_LEN, device)

    out, started = [], time.time()
    for start in range(0, len(q), 256):
        scores = q[start:start + 256] @ doc.T                 # (256, n_allowed)
        top = scores.topk(RAW_K, dim=1).indices.numpy()       # best first
        for r, row in enumerate(top):
            out.append(pick(allowed_t[row].numpy(), start + r, ok, skip, pool))
        if (start // 256) % 50 == 0:
            print(f"  neural {start + len(top)}/{len(pairs)}  {time.time() - started:.0f}s")
    return out


def main():
    """Mine negatives with BM25 and, unless --no-neural, the trained model; write the file; print statistics and random examples."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="base64")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--skip", type=int, default=3,
                    help="drop this many top candidates (likeliest false negatives)")
    ap.add_argument("--pool", type=int, default=30,
                    help="keep this many candidates per pair and source")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs (test)")
    ap.add_argument("--no-neural", action="store_true")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    corpus = load_corpus()
    pairs = load_pairs("train")
    if args.limit:
        pairs = pairs[:args.limit]
    allowed = [i for i, c in enumerate(corpus) if c["split"] == "train"]
    print(f"{len(pairs)} training pairs, {len(allowed)} train-split declarations")
    ok = build_filter(corpus, pairs)

    sources = {"bm25": bm25_negatives(corpus, pairs, allowed, ok, args.skip, args.pool)}
    if not args.no_neural:
        sources["neural"] = neural_negatives(corpus, pairs, allowed, ok, args.skip,
                                             args.pool, args.run, args.ckpt)

    path = DATA_DIR / "hard_negatives_train.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for pi in range(len(pairs)):
            row = {"pair": pi, **{k: v[pi] for k, v in sources.items()}}
            f.write(json.dumps(row) + "\n")
    print(f"wrote {path}")

    # ---- statistics ---------------------------------------------------------
    for name, lists in sources.items():
        sizes = np.array([len(x) for x in lists])
        same_mod = np.mean([corpus[j]["module"] == corpus[pairs[pi]["corpus_id"]]["module"]
                            for pi, x in enumerate(lists) for j in x]) if sizes.sum() else 0
        print(f"{name}: mean {sizes.mean():.1f} negatives/pair, "
              f"{(sizes == 0).sum()} pairs with none, "
              f"{100 * same_mod:.1f}% from the gold's own module")
    if len(sources) == 2:
        overlap = np.mean([len(set(a) & set(b)) / max(1, len(set(a) | set(b)))
                           for a, b in zip(sources["bm25"], sources["neural"])])
        print(f"mean overlap between bm25 and neural lists: {100 * overlap:.1f}%")

    # ---- look at some by eye --------------------------------------------------
    rng = random.Random(0)
    print("\n" + "=" * 78)
    for pi in rng.sample(range(len(pairs)), min(args.examples, len(pairs))):
        p = pairs[pi]
        print(f"QUERY: {p['query'][:200]}")
        print(f"GOLD:  {p['text'][:160]}")
        for name, lists in sources.items():
            for j in lists[pi][:4]:
                print(f"  [{name:6s}] {corpus[j]['text'][:150]}")
        print("-" * 78)


if __name__ == "__main__":
    main()
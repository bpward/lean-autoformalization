"""Evaluate the trained neural retriever on the FULL corpus, compare it with
BM25, and try a hybrid of the two.

Run:  python3 -u -m src.retrieval.eval_neural --run base64 --split val

Steps
  1. Load best.pt, embed all declarations once (cached on disk afterwards).
  2. Fair-comparison check: neural vs BM25 on the same small validation pool
     the training log used (20,551 declarations).
  3. Full corpus: neural alone, BM25 alone, and hybrids
         score = alpha * z(neural) + (1 - alpha) * z(BM25)
     where z() standardizes each query's scores (subtract mean, divide by
     standard deviation) so the two scales are comparable. alpha is chosen on
     val; test is looked at once, at the very end.
"""
import argparse
import time

import numpy as np
import torch

from .bm25 import BM25
from .dataset import MAX_DOC_LEN, MAX_QUERY_LEN
from .encode import encode_texts
from .evaluate import (DATA_DIR, evaluate, load_corpus, load_pairs, rank_of_gold,
                       summarize)
from .model import TextEncoder
from .tokenizer import load_tokenizer
from .train import CHECKPOINT_DIR, pick_device

KS = (1, 5, 10, 50, 100)


def load_model(path, tok, device):
    """Rebuild the encoder from a checkpoint's saved settings and load its weights (eval mode, on the device)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    a = ckpt["args"]
    model = TextEncoder(
        vocab_size=tok.get_vocab_size(), max_len=max(MAX_QUERY_LEN, MAX_DOC_LEN),
        dim=a["dim"], heads=a["heads"], layers=a["layers"], ff_dim=a["ff_dim"],
        out_dim=a["dim"], dropout=a["dropout"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    print(f"loaded {path} (epoch {ckpt['epoch']})")
    return model


def corpus_embeddings(model, tok, corpus, device, cache_path):
    """All declaration vectors, (N, D). Computed once, then read from cache."""
    if cache_path.exists():
        print(f"using cached embeddings {cache_path}")
        return torch.load(cache_path, weights_only=True)
    print(f"embedding {len(corpus)} declarations (this takes a while)...")
    started = time.time()
    emb = encode_texts(model, tok, [c["text"] for c in corpus], MAX_DOC_LEN, device)
    print(f"  done in {time.time() - started:.0f}s")
    torch.save(emb, cache_path)
    return emb


def line(name, ranks):
    """Print one table row: recall@k for each k, and MRR, from a list of gold ranks."""
    ranks = np.asarray(ranks, dtype=np.float64)
    parts = "  ".join(f"R@{k}={100 * (ranks <= k).mean():5.1f}%" for k in KS)
    print(f"  {name:28s} {parts}  MRR={(1.0 / ranks).mean():.3f}")


def pool_comparison(corpus, pairs, doc_emb, q_emb):
    """Neural and BM25 ranked against only the val-split declarations. The
    neural row should reproduce the final epoch's val numbers (MRR ~0.226)."""
    pool_ids = [i for i, c in enumerate(corpus) if c["split"] == "val"]
    position = {cid: p for p, cid in enumerate(pool_ids)}
    pool_emb = doc_emb[pool_ids].numpy()
    bm25 = BM25([corpus[i]["text"] for i in pool_ids], mode="stem")
    neural_ranks, bm25_ranks = [], []
    for qi, p in enumerate(pairs):
        gold = position[p["corpus_id"]]
        neural_ranks.append(rank_of_gold(pool_emb @ q_emb[qi].numpy(), gold))
        bm25_ranks.append(rank_of_gold(bm25.scores(p["query"]), gold))
    print(f"\nSame-pool comparison ({len(pool_ids)} declarations, {len(pairs)} queries)")
    line("neural", neural_ranks)
    line("BM25 (stem)", bm25_ranks)


def z(s):
    """Standardize a score vector (mean 0, standard deviation 1) so BM25 and neural scores can be mixed."""
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    """Embed the corpus, compare neural and BM25 on the val pool, then on the full corpus with hybrid weights; print the breakdown for the best weight."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="base64")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--alpha", type=float, default=None,
                    help="use this hybrid weight instead of searching (use for test)")
    args = ap.parse_args()

    device = pick_device()
    tok = load_tokenizer()
    corpus = load_corpus()
    pairs = load_pairs(args.split)
    run_dir = CHECKPOINT_DIR / args.run
    model = load_model(run_dir / f"{args.ckpt}.pt", tok, device)

    doc_emb = corpus_embeddings(model, tok, corpus, device,
                                run_dir / f"corpus_emb_{args.ckpt}.pt")
    q_emb = encode_texts(model, tok, [p["query"] for p in pairs], MAX_QUERY_LEN, device)
    doc_np = doc_emb.numpy()

    if args.split == "val":
        pool_comparison(corpus, pairs, doc_emb, q_emb)

    print("\nBuilding BM25 index over the full corpus...")
    bm25 = BM25([c["text"] for c in corpus], mode="stem")

    # One pass over the queries: rank of gold under neural, BM25 and each alpha.
    alphas = [args.alpha] if args.alpha is not None else [0.0, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    ranks = {a: [] for a in alphas}
    print(f"Scoring {len(pairs)} queries on the full corpus ({len(corpus)} declarations)...")
    for qi, p in enumerate(pairs):
        zn = z(doc_np @ q_emb[qi].numpy())
        zb = z(bm25.scores(p["query"]))
        for a in alphas:
            ranks[a].append(rank_of_gold(a * zn + (1 - a) * zb, p["corpus_id"]))

    print(f"\nFull corpus, {args.split} split (alpha = weight on neural)")
    for a in alphas:
        line(f"alpha={a:.2f}" + ("  (BM25 only)" if a == 0 else
                                  "  (neural only)" if a == 1 else ""), ranks[a])

    best = args.alpha if args.alpha is not None else max(
        alphas, key=lambda a: (1.0 / np.asarray(ranks[a], dtype=np.float64)).mean())
    print(f"\nBest alpha by MRR: {best}")

    # Full breakdown (exact / namespace / module, per kind) for the chosen setting.
    index = {p["query"]: qi for qi, p in enumerate(pairs)}

    def hybrid(query):
        """Score function for the chosen hybrid: best * z(neural) + (1 - best) * z(BM25)."""
        zn = z(doc_np @ q_emb[index[query]].numpy())
        return best * zn + (1 - best) * z(bm25.scores(query))

    print()
    summarize(evaluate(hybrid, pairs, corpus), pairs)


if __name__ == "__main__":
    main()
"""BM25 baselines: keyword matching between the English query and each
declaration's text (name + signature).

Three ways of turning text into matchable tokens (--mode):
  words  whole word pieces (the first baseline)
  stem   word pieces with simple suffix stripping (partitioned ~ partitionable)
  ngram  overlapping 4-character chunks of each word piece (singl-e ~ singl-eton)

Run:  python3 -m src.retrieval.bm25 --split val --mode stem
Use val while developing. Look at test once, at the end.
"""
import argparse
import math
import re
from array import array
from collections import Counter, defaultdict

import numpy as np

from .evaluate import evaluate, load_corpus, load_pairs, summarize

# Splits words at camelCase boundaries: "isLUBCsSup" -> is, LUB, Cs, Sup.
CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

STOPWORDS = {
    "the", "an", "of", "in", "to", "is", "if", "and", "or", "for", "we", "that",
    "this", "with", "on", "as", "by", "be", "are", "it", "at", "from", "then",
    "which", "has", "have", "can", "its", "any",
}

# (suffix, replacement), longest first. A suffix is only stripped if at least
# 3 letters remain, so "need" is not cut down to "ne".
SUFFIXES = [("ations", ""), ("ables", ""), ("ation", ""), ("ings", ""),
            ("able", ""), ("ness", ""), ("ies", "y"), ("ied", "y"),
            ("ing", ""), ("ity", ""), ("ed", ""), ("es", ""), ("s", "")]


def stem(token):
    for suffix, replacement in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def char_ngrams(token, n=4):
    """Overlapping n-character chunks of "<token>" ('<' and '>' mark the word
    boundaries, so a chunk at the start or end of a word is distinct)."""
    w = f"<{token}>"
    if len(w) <= n:
        return [w]
    return [w[i:i + n] for i in range(len(w) - n + 1)]


def tokenize(text, mode="words"):
    """Lowercase word pieces from English or Lean text. Splits on punctuation,
    underscores and camelCase; drops 1-letter tokens and a few stopwords.
    Non-ASCII symbols (α, ∀, ≤, ℍ) are dropped in this version."""
    words = []
    for word in re.findall(r"[A-Za-z0-9]+", text.replace("_", " ")):
        for t in CAMEL.findall(word):
            t = t.lower()
            if len(t) > 1 and t not in STOPWORDS:
                words.append(t)
    if mode == "stem":
        return [stem(t) for t in words]
    if mode == "ngram":
        return [g for t in words for g in char_ngrams(t)]
    return words


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75, mode="words", max_df_frac=1.0):
        """max_df_frac: ignore terms that occur in more than this fraction of
        declarations. They carry little signal and (for n-grams) make scoring
        slow, because every query would touch their huge lists."""
        self.n = len(texts)
        self.mode = mode
        lengths = []
        # term -> (array of doc ids, array of term counts)
        postings = defaultdict(lambda: (array("i"), array("f")))
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text, mode))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                ids, tfs = postings[term]
                ids.append(i)
                tfs.append(tf)
        lengths = np.array(lengths, dtype=np.float32)
        avg_len = max(float(lengths.mean()), 1e-9)

        # Precompute each (term, doc) weight once; scoring a query is then
        # just adding up the weights of its terms.
        self.index = {}
        max_df = max_df_frac * self.n
        for term, (ids, tfs) in postings.items():
            if len(ids) > max_df:
                continue
            ids = np.array(ids, dtype=np.int32)
            tfs = np.array(tfs, dtype=np.float32)
            df = len(ids)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            norm = k1 * (1 - b + b * lengths[ids] / avg_len)
            self.index[term] = (ids, (idf * tfs * (k1 + 1) / (tfs + norm))
                                .astype(np.float32))

    def scores(self, query):
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query, self.mode)):
            if term in self.index:
                ids, w = self.index[term]
                s[ids] += w   # ids are unique within a term, so this is safe
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--mode", default="stem", choices=["words", "stem", "ngram"])
    ap.add_argument("--max-df", type=float, default=None,
                    help="ignore terms in more than this fraction of declarations "
                         "(default: 1.0, or 0.05 for ngram)")
    args = ap.parse_args()
    max_df = args.max_df
    if max_df is None:
        max_df = 0.05 if args.mode == "ngram" else 1.0

    corpus = load_corpus()
    pairs = load_pairs(args.split)
    print(f"corpus {len(corpus)} declarations, {len(pairs)} {args.split} queries")
    print(f"mode={args.mode}  max_df={max_df}")
    print("building BM25 index...")
    bm25 = BM25([c["text"] for c in corpus], mode=args.mode, max_df_frac=max_df)
    print(f"index has {len(bm25.index)} distinct terms")
    print("evaluating...")
    results = evaluate(bm25.scores, pairs, corpus)
    summarize(results, pairs)


if __name__ == "__main__":
    main()
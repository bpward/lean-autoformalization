"""BPE tokenizer for queries (English docstrings) and declarations (Lean text).

Uses the Hugging Face `tokenizers` library (pip install tokenizers).

  python3 -m src.retrieval.tokenizer --train [--vocab-size 16000]
  python3 -m src.retrieval.tokenizer --inspect

Design:
  * One vocabulary shared by queries and declarations.
  * Text is first split into word-like chunks at camelCase boundaries,
    underscores, digits and punctuation, so `IsTwoSided` -> Is | Two | Sided
    and `isLUB_csSup` -> is | LUB | _ | cs | Sup. BPE then merges frequent
    character sequences *inside* each chunk only.
  * Byte-level: any character (∀, ℍ, α) can be encoded; nothing is "unknown".
  * Case is kept (no lowercasing).
  * Trained only on the train split, so val/test text never shapes the vocabulary.
  * `[NAME]` is a special token: the placeholder that replaces a declaration's
    own name in training queries (see data.py).
"""
import argparse
import random

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from .evaluate import DATA_DIR, load_corpus, load_pairs

TOKENIZER_PATH = DATA_DIR / "tokenizer.json"

# Order fixes the ids: [PAD] = 0, [UNK] = 1, [NAME] = 2.
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[NAME]"]

# One chunk per match; an optional leading space stays attached to the chunk
# after it (so " of" is one chunk, not a space plus "of"):
#   UPPERCASE run not followed by a lowercase letter   (LUB, SL)
#   optional capital + lowercase letters               (Sided, cs, of)
#   digits                                             (3, 10)
#   any single other character                         (. _ { α ∀ ≤ ...)
#   whitespace run                                     (newlines, double spaces)
SPLIT_PATTERN = r" ?[A-Z]+(?![a-z])| ?[A-Z]?[a-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]|\s+"


def build_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        # isolated: every match becomes its own chunk
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        # map bytes to printable characters; use_regex=False so it does not
        # re-split our chunks with its own (GPT-2) pattern
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def training_texts():
    """Declaration texts and queries from the train split only."""
    for c in load_corpus():
        if c["split"] == "train":
            yield c["text"]
    for p in load_pairs("train"):
        yield p["query"]


def train(vocab_size, path=TOKENIZER_PATH):
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,                      # a merge must occur at least twice
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes
        show_progress=True,
    )
    tok.train_from_iterator(training_texts(), trainer=trainer)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    print(f"saved tokenizer with {tok.get_vocab_size()} pieces to {path}")
    return tok


def load_tokenizer(path=TOKENIZER_PATH):
    return Tokenizer.from_file(str(path))


def pieces(tok, text):
    """The pieces a text is split into, with ▁ marking a leading space."""
    return [tok.decode([i], skip_special_tokens=False)
        .replace(" ", "▁").replace("\n", "\\n")
        for i in tok.encode(text).ids]


def length_stats(tok, texts, label):
    lengths = np.array([len(e.ids) for e in tok.encode_batch(texts)])
    p50, p90, p95, p99 = np.percentile(lengths, [50, 90, 95, 99])
    print(f"{label}: median {p50:.0f}, p90 {p90:.0f}, p95 {p95:.0f}, "
          f"p99 {p99:.0f}, max {lengths.max()}")
    for limit in (64, 128, 192, 256):
        print(f"    fit within {limit} pieces: {100 * (lengths <= limit).mean():5.1f}%")


def inspect(n_sample=20000, n_show=4, seed=0):
    tok = load_tokenizer()
    print(f"vocabulary: {tok.get_vocab_size()} pieces; "
          f"[NAME] id = {tok.token_to_id('[NAME]')}\n")

    rng = random.Random(seed)
    decls = [c["text"] for c in load_corpus() if c["split"] == "train"]
    queries = [p["query"] for p in load_pairs("train")]
    decls = rng.sample(decls, min(n_sample, len(decls)))
    queries = rng.sample(queries, min(n_sample, len(queries)))

    print("--- how real texts are split ---")
    for text in rng.sample(decls, n_show):
        print("DECL ", text[:160])
        print("     ", " | ".join(pieces(tok, text)[:40]), "\n")
    for text in rng.sample(queries, n_show):
        print("QUERY", text[:160])
        print("     ", " | ".join(pieces(tok, text)[:40]), "\n")
    print("masked-name check:",
          " | ".join(pieces(tok, "The [NAME] of a group is a subgroup.")), "\n")

    print("--- sequence lengths (to choose a maximum length) ---")
    length_stats(tok, decls, "declarations")
    length_stats(tok, queries, "queries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--vocab-size", type=int, default=16000)
    args = ap.parse_args()
    if args.train:
        train(args.vocab_size)
    if args.inspect:
        inspect()
    if not (args.train or args.inspect):
        ap.print_help()


if __name__ == "__main__":
    main()
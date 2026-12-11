"""Training data for the retriever: tokenized (query, declaration) pairs,
batched with padding.

  python3 -m src.retrieval.dataset      # builds a real batch and checks it

Each training example is (query ids, declaration ids, group id):
  * ids are lists of integers from the tokenizer, cut to a maximum length;
    truncation keeps the START of a text, so a declaration's name survives.
  * group id is the same for pairs with identical query text (for example the
    additive and multiplicative versions of a lemma that share a docstring).
    The loss will use it to avoid punishing the model for ranking one of two
    equally correct declarations above the other.
"""
import json
import random

import torch
from torch.utils.data import DataLoader, Dataset

from .evaluate import DATA_DIR, load_corpus, load_pairs
from .tokenizer import load_tokenizer

PAD_ID = 0            # the [PAD] token
MAX_QUERY_LEN = 128   # 99.7% of queries fit
MAX_DOC_LEN = 256     # 97.9% of declarations fit


def encode_all(tok, texts, max_len):
    """Token ids for every text, each cut to max_len."""
    return [e.ids[:max_len] for e in tok.encode_batch(texts)]


class PairDataset(Dataset):
    """Training pairs. With `negatives` (path to hard_negatives_train.jsonl from
    mine_negatives.py), each example also carries one hard-negative
    declaration, drawn at random from that pair's mined list EVERY TIME the
    example is fetched (so each epoch sees different negatives)."""

    def __init__(self, split="train", tok=None, negatives=None):
        """Tokenize all pairs once; if `negatives` is a path, also load and tokenize the mined hard negatives."""
        tok = tok or load_tokenizer()
        pairs = load_pairs(split)
        # Tokenize everything once, up front, so training never waits on it.
        self.queries = encode_all(tok, [p["query"] for p in pairs], MAX_QUERY_LEN)
        self.docs = encode_all(tok, [p["text"] for p in pairs], MAX_DOC_LEN)
        self.gold = [p["corpus_id"] for p in pairs]
        # Same query text -> same group id.
        group_of = {}
        self.groups = [group_of.setdefault(p["query"], len(group_of)) for p in pairs]

        self.neg_lists = None
        if negatives:
            self._load_negatives(negatives, tok, len(pairs))

    def _load_negatives(self, path, tok, n_pairs):
        """Read the mined negatives file (union of its sources per pair) and tokenize the declarations that occur in it."""
        rows = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                # union of the sources, duplicates removed, order kept
                rows[r["pair"]] = list(dict.fromkeys(
                    r.get("bm25", []) + r.get("neural", [])))
        self.neg_lists = [rows.get(i, []) for i in range(n_pairs)]
        # Tokenize only the declarations that appear as negatives.
        needed = sorted({j for lst in self.neg_lists for j in lst})
        corpus = load_corpus()
        ids = encode_all(tok, [corpus[j]["text"] for j in needed], MAX_DOC_LEN)
        self.neg_tokens = dict(zip(needed, ids))
        print(f"hard negatives: {len(needed)} distinct declarations, "
              f"{sum(1 for x in self.neg_lists if not x)} pairs without any")

    def __len__(self):
        """Number of training pairs."""
        return len(self.queries)

    def __getitem__(self, i):
        """One example: (query ids, gold ids, group) or, with negatives, (..., negative ids, gold corpus id, negative corpus id). A fresh negative is drawn each call."""
        if self.neg_lists is None:
            return self.queries[i], self.docs[i], self.groups[i]
        if self.neg_lists[i]:
            j = random.choice(self.neg_lists[i])
            neg, neg_id = self.neg_tokens[j], j
        else:
            # No negative: pass the gold text as a placeholder (valid text, so
            # the encoder never sees an all-padding row) and mark it with id -1
            # so the loss ignores this column.
            neg, neg_id = self.docs[i], -1
        return (self.queries[i], self.docs[i], self.groups[i],
                neg, self.gold[i], neg_id)


def pad_batch(seqs, pad_id=PAD_ID):
    """Pad lists of ids to the longest one in the batch.

    Returns (ids, mask) as lists of lists. mask is 1 for real pieces and 0 for
    padding, so the model can ignore the padding.
    """
    longest = max(len(s) for s in seqs)
    ids = [s + [pad_id] * (longest - len(s)) for s in seqs]
    mask = [[1] * len(s) + [0] * (longest - len(s)) for s in seqs]
    return ids, mask


def collate(batch):
    """Turn a list of examples into one batch of tensors."""
    with_negatives = len(batch[0]) == 6
    if with_negatives:
        queries, docs, groups, negs, golds, neg_ids = zip(*batch)
    else:
        queries, docs, groups = zip(*batch)
    q_ids, q_mask = pad_batch(list(queries))
    d_ids, d_mask = pad_batch(list(docs))
    out = {
        "q_ids": torch.tensor(q_ids), "q_mask": torch.tensor(q_mask, dtype=torch.bool),
        "d_ids": torch.tensor(d_ids), "d_mask": torch.tensor(d_mask, dtype=torch.bool),
        "group": torch.tensor(groups),
    }
    if with_negatives:
        n_ids, n_mask = pad_batch(list(negs))
        out.update({
            "n_ids": torch.tensor(n_ids), "n_mask": torch.tensor(n_mask, dtype=torch.bool),
            "gold_id": torch.tensor(golds), "neg_id": torch.tensor(neg_ids),
        })
    return out


def make_loader(split="train", batch_size=256, shuffle=True, seed=0, tok=None):
    """A DataLoader over the pairs of a split: shuffled with a fixed seed for training, batches all the same size."""
    ds = PairDataset(split, tok)
    gen = torch.Generator()
    gen.manual_seed(seed)   # same shuffling order every run
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        drop_last=shuffle,        # training batches all the same size
        collate_fn=collate, generator=gen,
    )


def main():
    """Build a real batch and print its shapes, the padding share and one decoded example (a quick check)."""
    tok = load_tokenizer()
    loader = make_loader("train", batch_size=256, tok=tok)
    ds = loader.dataset
    print(f"{len(ds)} training pairs, {len(loader)} batches of 256")
    n_shared = len(ds) - len(set(ds.groups))
    print(f"pairs whose query text is shared with another pair: {n_shared}")

    batch = next(iter(loader))
    print()
    for key, value in batch.items():
        print(f"{key:7s} shape {tuple(value.shape)}  dtype {value.dtype}")

    print()
    for side, label in (("q", "query"), ("d", "declaration")):
        ids, mask = batch[f"{side}_ids"], batch[f"{side}_mask"]
        padding = 100 * (1 - mask.float().mean().item())
        print(f"{label}: {padding:.1f}% of positions in this batch are padding")
        first = tok.decode(ids[0][mask[0]].tolist(), skip_special_tokens=False)
        print(f"  first example, decoded back: {first[:200]}")


if __name__ == "__main__":
    main()
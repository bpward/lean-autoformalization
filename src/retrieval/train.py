"""Train the two-tower retriever.

Quick sanity check first (the model should be able to memorize 512 pairs):
  python3 -m src.retrieval.train --subset 512 --batch-size 64 --epochs 40 \
      --lr 1e-3 --warmup 20 --dropout 0.0 --val-every 0 --run-name overfit

Real run:
  python3 -m src.retrieval.train --run-name base
"""
import os

# Must be set before torch is imported: if the Apple GPU backend lacks an
# operation, fall back to the CPU for that operation instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import MAX_DOC_LEN, MAX_QUERY_LEN, PairDataset, collate
from .encode import encode_texts
from .evaluate import DATA_DIR, load_corpus, load_pairs
from .loss import ContrastiveLoss
from .model import TextEncoder, count_parameters
from .tokenizer import load_tokenizer

CHECKPOINT_DIR = DATA_DIR / "checkpoints"


def pick_device():
    """The best available device: Apple GPU (mps), then NVIDIA (cuda), then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_optimizer(model, loss_fn, lr, weight_decay):
    """AdamW. Weight decay only on matrices; not on biases, norms or the
    temperature."""
    decay, no_decay = [], []
    for p in list(model.parameters()) + list(loss_fn.parameters()):
        (decay if p.ndim >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr)


def lr_multiplier(step, total_steps, warmup, floor=0.1):
    """Linear warmup from ~0 to 1, then cosine decay down to `floor`."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def build_validation(tok):
    """Validation pool: every declaration in the val split. Each val query is
    ranked against this pool (about 5% of the corpus), a cheaper proxy for the
    full-corpus evaluation that comes later. Its numbers are NOT comparable to
    the full-corpus BM25 numbers."""
    corpus = load_corpus()
    pool = [c for c in corpus if c["split"] == "val"]
    position = {c["id"]: i for i, c in enumerate(pool)}
    pairs = load_pairs("val")
    return {
        "queries": [p["query"] for p in pairs],
        "pool_texts": [c["text"] for c in pool],
        "gold": torch.tensor([position[p["corpus_id"]] for p in pairs]),
    }


@torch.no_grad()
def validate(model, tok, device, val):
    """Recall@1/10/100 and MRR of the val queries against the val declaration pool (a proxy, not the full corpus)."""
    q = encode_texts(model, tok, val["queries"], MAX_QUERY_LEN, device)
    d = encode_texts(model, tok, val["pool_texts"], MAX_DOC_LEN, device)
    ranks = []
    for start in range(0, len(q), 512):
        scores = q[start:start + 512] @ d.T                       # (chunk, pool)
        rows = torch.arange(len(scores))
        gold_score = scores[rows, val["gold"][start:start + 512]][:, None]
        # rank = declarations scoring higher + ties (including gold itself)
        ranks.append((scores > gold_score).sum(1) + (scores == gold_score).sum(1))
    ranks = torch.cat(ranks).float()
    return {
        "recall@1": (ranks <= 1).float().mean().item(),
        "recall@10": (ranks <= 10).float().mean().item(),
        "recall@100": (ranks <= 100).float().mean().item(),
        "mrr": (1.0 / ranks).mean().item(),
        "pool_size": len(val["pool_texts"]),
    }


def save_checkpoint(path, model, loss_fn, args, epoch, metrics):
    """Save the model, the loss (temperature), the settings, the epoch and its metrics to one file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "loss": loss_fn.state_dict(),
                "args": vars(args), "epoch": epoch, "metrics": metrics}, path)


def parse_args():
    """Command-line settings; the defaults are those of the real run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=200, help="warmup steps")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset", type=int, default=0,
                    help="train on only the first N pairs (sanity check)")
    ap.add_argument("--val-every", type=int, default=1,
                    help="validate every N epochs (0 = never)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--hard-negs", action="store_true",
                    help="add one mined hard negative per query (see mine_negatives.py)")
    ap.add_argument("--neg-file", default=str(DATA_DIR / "hard_negatives_train.jsonl"))
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint (model and temperature) "
                         "instead of random weights")
    return ap.parse_args()


def main():
    """Train: build data, model, optimizer; loop over epochs with validation; save last.pt, best.pt (by val MRR) and history.json."""
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = pick_device()
    tok = load_tokenizer()
    print(f"device: {device}")

    ds = PairDataset("train", tok, negatives=args.neg_file if args.hard_negs else None)
    if args.subset:
        ds = Subset(ds, list(range(args.subset)))
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        drop_last=True, collate_fn=collate, generator=gen)
    print(f"{len(ds)} training pairs, {len(loader)} steps per epoch")

    model = TextEncoder(
        vocab_size=tok.get_vocab_size(),
        max_len=max(MAX_QUERY_LEN, MAX_DOC_LEN),
        dim=args.dim, heads=args.heads, layers=args.layers,
        ff_dim=args.ff_dim, out_dim=args.dim, dropout=args.dropout,
    ).to(device)
    loss_fn = ContrastiveLoss().to(device)
    if args.init:
        ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        loss_fn.load_state_dict(ckpt["loss"])
        print(f"initialized from {args.init} (its epoch {ckpt['epoch']})")
    print(f"model parameters: {count_parameters(model):,}")

    optimizer = make_optimizer(model, loss_fn, args.lr, args.weight_decay)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_multiplier(s, total_steps, args.warmup))

    val = build_validation(tok) if args.val_every else None
    run_dir = CHECKPOINT_DIR / args.run_name
    history, best_mrr, step = [], -1.0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        loss_sum = acc_sum = 0.0
        for i, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            q = model(batch["q_ids"], batch["q_mask"])
            d = model(batch["d_ids"], batch["d_mask"])
            if args.hard_negs:
                n = model(batch["n_ids"], batch["n_mask"])
                loss, acc = loss_fn(q, d, batch["group"], n,
                                    batch["gold_id"], batch["neg_id"])
            else:
                loss, acc = loss_fn(q, d, batch["group"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            loss_sum += loss.item()
            acc_sum += acc.item()
            if step % args.log_every == 0:
                scale = loss_fn.log_scale.clamp(max=loss_fn.max_log_scale).exp().item()
                print(f"  step {step}  loss {loss.item():.3f}  in-batch acc "
                      f"{acc.item():.3f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                      f"scale {scale:.1f}")

        record = {"epoch": epoch, "train_loss": loss_sum / i, "train_acc": acc_sum / i,
                  "seconds": round(time.time() - started, 1)}
        if val and epoch % args.val_every == 0:
            record.update({f"val_{k}": v for k, v in validate(model, tok, device, val).items()})
        history.append(record)
        print(json.dumps(record))

        save_checkpoint(run_dir / "last.pt", model, loss_fn, args, epoch, record)
        if "val_mrr" in record and record["val_mrr"] > best_mrr:
            best_mrr = record["val_mrr"]
            save_checkpoint(run_dir / "best.pt", model, loss_fn, args, epoch, record)
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))

    print(f"done. checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
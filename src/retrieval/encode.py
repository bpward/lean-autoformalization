"""Encode lists of texts into unit vectors, efficiently, for evaluation and indexing."""
import torch

from .dataset import pad_batch


@torch.no_grad()
def encode_texts(model, tok, texts, max_len, device, batch_size=256):
    """Unit-length vectors for `texts`, as a CPU tensor in the ORIGINAL order.

    Texts are processed in order of length, so each batch holds texts of
    similar length and little is wasted on padding. Switches the model to eval
    mode; the caller must call model.train() again if training continues.
    """
    model.eval()
    ids = [e.ids[:max_len] for e in tok.encode_batch(texts)]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = torch.empty(len(ids), model.project.out_features)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        batch_ids, batch_mask = pad_batch([ids[i] for i in chunk])
        vectors = model(
            torch.tensor(batch_ids, device=device),
            torch.tensor(batch_mask, dtype=torch.bool, device=device),
        )
        out[torch.tensor(chunk)] = vectors.cpu()
    return out
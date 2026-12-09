from types import SimpleNamespace

import torch

from src.retrieval.encode import encode_texts
from src.retrieval.model import TextEncoder


class FakeTokenizer:
    """Stands in for the real tokenizer: one id per character."""

    def encode_batch(self, texts):
        return [SimpleNamespace(ids=[ord(c) % 90 + 3 for c in t]) for t in texts]


def test_encode_texts_matches_one_at_a_time_and_keeps_order():
    torch.manual_seed(0)
    model = TextEncoder(vocab_size=100, max_len=16, dim=32, heads=4, layers=2,
                        ff_dim=64, out_dim=32, dropout=0.0)
    tok = FakeTokenizer()
    cpu = torch.device("cpu")
    texts = ["ab", "abcdefg", "xyz", "q", "hello world", "lean"]

    together = encode_texts(model, tok, texts, 16, cpu, batch_size=2)
    assert together.shape == (len(texts), 32)
    for i, text in enumerate(texts):
        alone = encode_texts(model, tok, [text], 16, cpu, batch_size=1)[0]
        assert torch.allclose(together[i], alone, atol=1e-5)
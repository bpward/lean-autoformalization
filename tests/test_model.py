import torch
import torch.nn.functional as F

from src.retrieval.model import (
    Embeddings, SelfAttention, TextEncoder, TransformerBlock, count_parameters)

DIM, HEADS = 32, 4


def test_embeddings_shape():
    emb = Embeddings(vocab_size=100, max_len=16, dim=DIM, dropout=0.0)
    ids = torch.randint(1, 100, (3, 10))
    assert emb(ids).shape == (3, 10, DIM)


def test_same_piece_differs_by_position():
    emb = Embeddings(vocab_size=100, max_len=16, dim=DIM, dropout=0.0)
    out = emb(torch.tensor([[7, 7]]))
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_attention_shape():
    torch.manual_seed(0)
    attn = SelfAttention(DIM, HEADS, dropout=0.0)
    x = torch.randn(3, 10, DIM)
    mask = torch.ones(3, 10, dtype=torch.bool)
    assert attn(x, mask).shape == (3, 10, DIM)


def test_attention_matches_pytorch_reference():
    """Our hand-written attention should equal PyTorch's built-in one."""
    torch.manual_seed(0)
    attn = SelfAttention(DIM, HEADS, dropout=0.0).eval()
    x = torch.randn(2, 9, DIM)
    mask = torch.tensor([[True] * 9, [True] * 5 + [False] * 4])

    q, k, v = attn.qkv(x).chunk(3, dim=-1)
    split = lambda t: t.reshape(2, 9, HEADS, DIM // HEADS).transpose(1, 2)
    ref = F.scaled_dot_product_attention(
        split(q), split(k), split(v), attn_mask=mask[:, None, None, :])
    ref = attn.out(ref.transpose(1, 2).reshape(2, 9, DIM))

    assert torch.allclose(attn(x, mask), ref, atol=1e-5)


def test_padding_does_not_change_real_positions():
    """Real positions must get the same result with or without padding."""
    torch.manual_seed(0)
    attn = SelfAttention(DIM, HEADS, dropout=0.0).eval()
    plain = torch.randn(1, 5, DIM)
    padded = torch.cat([plain, torch.randn(1, 3, DIM)], dim=1)   # garbage padding
    mask = torch.tensor([[True] * 5 + [False] * 3])

    out_plain = attn(plain, torch.ones(1, 5, dtype=torch.bool))
    out_padded = attn(padded, mask)
    assert torch.allclose(out_plain, out_padded[:, :5], atol=1e-5)


def small_encoder():
    torch.manual_seed(0)
    return TextEncoder(vocab_size=100, max_len=16, dim=DIM, heads=HEADS, layers=2,
                       ff_dim=64, out_dim=DIM, dropout=0.0).eval()


def test_block_keeps_shape():
    block = TransformerBlock(DIM, HEADS, ff_dim=64, dropout=0.0).eval()
    x = torch.randn(3, 10, DIM)
    mask = torch.ones(3, 10, dtype=torch.bool)
    assert block(x, mask).shape == (3, 10, DIM)


def test_encoder_output_shape_and_unit_length():
    enc = small_encoder()
    ids = torch.randint(1, 100, (4, 12))
    mask = torch.ones(4, 12, dtype=torch.bool)
    out = enc(ids, mask)
    assert out.shape == (4, DIM)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_batching_does_not_change_a_texts_vector():
    """A text must get the same vector alone as inside a padded batch."""
    enc = small_encoder()
    a = torch.tensor([[5, 9, 12, 7, 3]])
    b = torch.tensor([[4, 8, 15, 16, 23, 42, 8, 1]])
    alone = enc(a, torch.ones(1, 5, dtype=torch.bool))

    batch = torch.tensor([[5, 9, 12, 7, 3, 0, 0, 0],
                          [4, 8, 15, 16, 23, 42, 8, 1]])
    mask = torch.tensor([[True] * 5 + [False] * 3, [True] * 8])
    in_batch = enc(batch, mask)

    assert torch.allclose(alone[0], in_batch[0], atol=1e-5)
    alone_b = enc(b, torch.ones(1, 8, dtype=torch.bool))
    assert torch.allclose(alone_b[0], in_batch[1], atol=1e-5)


def test_every_parameter_receives_a_gradient():
    enc = small_encoder().train()
    ids = torch.randint(1, 100, (4, 12))
    mask = torch.ones(4, 12, dtype=torch.bool)
    enc(ids, mask).sum().backward()
    missing = [n for n, p in enc.named_parameters() if p.grad is None]
    assert not missing, missing


def test_parameter_count_is_positive():
    assert count_parameters(small_encoder()) > 0
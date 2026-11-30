import pytest
import torch

from src.models.bilstm_crf.char_encoder import CharBiLSTM, CharCNN


@pytest.mark.parametrize("encoder_cls,kw", [
    (CharCNN, {"char_dim": 12, "num_filters": 16, "kernel_size": 3, "dropout": 0.2, "pad_idx": 0}),
    (CharBiLSTM, {"char_dim": 12, "hidden_dim": 8, "dropout": 0.2, "pad_idx": 0}),
])
def test_char_encoder_shape_zero_pad_and_padding_invariance(encoder_cls, kw):
    torch.manual_seed(7)
    enc = encoder_cls(n_chars=30, **kw)
    enc.eval()

    # Batch=2, T=3, L=4: slot (0, 2) and (1, 1), (1, 2) are completely padded
    chars = torch.tensor([
        [[3, 4, 5, 0], [6, 7, 0, 0], [0, 0, 0, 0]],
        [[8, 9, 10, 11], [0, 0, 0, 0], [0, 0, 0, 0]],
    ], dtype=torch.long)

    out = enc(chars)
    assert out.shape == (2, 3, enc.out_dim)

    # All-pad word slots must output exact zeros
    assert torch.equal(out[0, 2], torch.zeros(enc.out_dim))
    assert torch.equal(out[1, 1], torch.zeros(enc.out_dim))
    assert torch.equal(out[1, 2], torch.zeros(enc.out_dim))
    assert not torch.all(out[0, 0] == 0)

    # Trailing char padding invariance in eval mode: L -> L + 5
    extra_pad = torch.zeros(2, 3, 5, dtype=torch.long)
    chars_padded = torch.cat([chars, extra_pad], dim=2)
    out_padded = enc(chars_padded)
    assert out_padded.shape == (2, 3, enc.out_dim)
    assert torch.allclose(out_padded[0, 0], out[0, 0], atol=1e-6)
    assert torch.allclose(out_padded[0, 1], out[0, 1], atol=1e-6)
    assert torch.allclose(out_padded[1, 0], out[1, 0], atol=1e-6)
    assert torch.equal(out_padded[0, 2], torch.zeros(enc.out_dim))


@pytest.mark.parametrize("encoder_cls,kw", [
    (CharCNN, {"char_dim": 10, "num_filters": 12, "kernel_size": 3, "dropout": 0.0, "pad_idx": 0}),
    (CharBiLSTM, {"char_dim": 10, "hidden_dim": 6, "dropout": 0.0, "pad_idx": 0}),
])
def test_char_encoder_gradient_flow(encoder_cls, kw):
    torch.manual_seed(11)
    enc = encoder_cls(n_chars=25, **kw)
    chars = torch.tensor([[[2, 3, 4, 0], [0, 0, 0, 0]]], dtype=torch.long)

    out = enc(chars)
    loss = out.sum()
    loss.backward()

    assert enc.emb.weight.grad is not None
    assert torch.equal(enc.emb.weight.grad[0], torch.zeros_like(enc.emb.weight.grad[0]))
    assert enc.emb.weight.grad[2:5].abs().sum().item() > 0
    for name, p in enc.named_parameters():
        if name != "emb.weight":
            assert p.grad is not None and p.grad.abs().sum().item() > 0


def test_char_bilstm_invalid_hidden_dim():
    with pytest.raises(ValueError, match="hidden_dim"):
        CharBiLSTM(n_chars=20, hidden_dim=0)
    with pytest.raises(ValueError, match="hidden_dim"):
        CharBiLSTM(n_chars=20, hidden_dim=-3)


        
import torch

from src.data_loader.conll_dataset import NERDataset, build_vocabs, make_loader
from src.models.bilstm_crf import BiLSTMCRF


def _make_sample_batch():
    sample_data = [
        (["Hà_Nội", "là", "thủ_đô", "Việt_Nam"], ["B-LOC", "O", "O", "B-LOC"]),
        (["Nguyễn_Văn_A", "sinh_sống", "ở", "Đà_Nẵng"], ["B-PER", "O", "O", "B-LOC"]),
        (
            ["Tập_đoàn", "FPT", "đặt", "trụ_sở", "tại", "Cầu_Giấy"],
            ["O", "B-ORG", "O", "O", "O", "B-LOC"],
        ),
    ]
    wv, cv, tag2id, id2tag = build_vocabs(sample_data, lower_words=True)
    ds = NERDataset(sample_data, wv, cv, tag2id, lower_words=True)
    loader = make_loader(ds, batch_size=len(sample_data), shuffle=False)
    batch = next(iter(loader))
    return sample_data, wv, cv, tag2id, id2tag, batch


def test_bilstm_variants_shapes_and_losses():
    sample_data, wv, cv, tag2id, id2tag, batch = _make_sample_batch()
    expected_lens = [len(toks) for toks, _ in sample_data]

    configs = [
        dict(use_char=True, char_encoder_type="cnn", use_crf=True, constrain_bio=False),
        dict(use_char=True, char_encoder_type="bilstm", use_crf=True, constrain_bio=False),
        dict(use_char=False, char_encoder_type="cnn", use_crf=True, constrain_bio=False),
        dict(use_char=False, char_encoder_type="cnn", use_crf=False, constrain_bio=False),
        dict(use_char=True, char_encoder_type="cnn", use_crf=True, constrain_bio=True),
    ]

    for cfg in configs:
        model = BiLSTMCRF(
            vocab_size=len(wv),
            num_tags=len(tag2id),
            n_chars=len(cv),
            word_dim=32,
            char_dim=16,
            char_filters=20,
            char_dropout=0.25,
            hidden=32,
            num_layers=1,
            dropout=0.1,
            word_dropout=0.0,
            id_to_tag=id2tag,
            **cfg,
        )
        if cfg["use_char"]:
            assert model.char_enc.drop.p == 0.25
        if not cfg["use_crf"]:
            assert model.crf is None
        else:
            assert model.crf is not None

        loss = model.loss(batch)
        assert loss.ndim == 0
        assert not torch.isnan(loss)
        loss.backward()

        preds = model.predict(batch)
        assert [len(p) for p in preds] == expected_lens

        # Nếu bật constrain_bio, không bao giờ sinh chuyển tiếp I- không hợp lệ
        if cfg["constrain_bio"]:
            for seq in preds:
                tag_seq = [id2tag[i] for i in seq]
                assert not tag_seq[0].startswith("I-")
                for prev, cur in zip(tag_seq, tag_seq[1:]):
                    if cur.startswith("I-"):
                        assert prev != "O" and prev[2:] == cur[2:]


def test_freeze_emb_and_softmax_empty_mask():
    _, wv, cv, tag2id, id2tag, batch = _make_sample_batch()
    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=16,
        use_char=False,
        use_crf=False,
        freeze_emb=True,
        hidden=16,
        num_layers=1,
        dropout=0.0,
        word_dropout=0.0,
        id_to_tag=id2tag,
    )
    assert model.word_emb.weight.requires_grad is False
    w_before = model.word_emb.weight.detach().clone()

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01)
    opt.zero_grad()
    loss = model.loss(batch)
    loss.backward()
    opt.step()

    assert model.word_emb.weight.grad is None
    assert torch.equal(model.word_emb.weight, w_before)

    # Kiểm tra edge case mask toàn False ở chế độ Softmax
    empty_mask_batch = dict(batch)
    empty_mask_batch["mask"] = torch.zeros_like(batch["mask"])
    zero_loss = model.loss(empty_mask_batch)
    assert zero_loss.item() == 0.0
    assert not torch.isnan(zero_loss)


def test_predict_preserves_training_mode():
    _, wv, cv, tag2id, id2tag, batch = _make_sample_batch()
    for use_crf in (True, False):
        model = BiLSTMCRF(
            vocab_size=len(wv),
            num_tags=len(tag2id),
            n_chars=len(cv),
            word_dim=16,
            char_dim=8,
            char_filters=12,
            hidden=16,
            num_layers=1,
            use_crf=use_crf,
            id_to_tag=id2tag,
        )
        model.train()
        assert model.training is True
        _ = model.predict(batch)
        assert model.training is True

        model.eval()
        assert model.training is False
        _ = model.predict(batch)
        assert model.training is False


def test_overfit_one_batch_crf_and_softmax():
    sample_data, wv, cv, tag2id, id2tag, batch = _make_sample_batch()

    for use_crf in (True, False):
        torch.manual_seed(42)
        model = BiLSTMCRF(
            vocab_size=len(wv),
            num_tags=len(tag2id),
            n_chars=len(cv),
            word_dim=32,
            char_dim=16,
            char_filters=20,
            char_dropout=0.0,
            hidden=32,
            num_layers=1,
            dropout=0.0,
            word_dropout=0.0,
            use_crf=use_crf,
            id_to_tag=id2tag,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

        model.train()
        for _ in range(150):
            optimizer.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            optimizer.step()

        final_loss = loss.item()
        assert final_loss < 0.1, (
            f"use_crf={use_crf} should overfit batch with loss < 0.1, got {final_loss:.4f}"
        )

        model.eval()
        preds = model.predict(batch)
        for b in range(len(sample_data)):
            true_tags = [tag2id[t] for t in sample_data[b][1]]
            assert preds[b] == true_tags, f"use_crf={use_crf} sample {b}: {preds[b]} != {true_tags}"

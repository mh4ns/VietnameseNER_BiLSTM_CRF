import numpy as np
import pytest

from src.data_loader import (
    PAD,
    UNK,
    Vocab,
    build_embedding_matrix,
    inspect_coverage,
    load_pretrained,
    train_word2vec,
)


def _sample_vocab() -> Vocab:
    tokens = [
        "Hà_Nội", "Hà_Nội", "Hà_Nội",
        "Việt_Nam", "Việt_Nam",
        "Apple", "Apple", "Apple", "Apple",
        "hiếm_gặp",
        "cực_hiếm", "cực_hiếm", "cực_hiếm", "cực_hiếm", "cực_hiếm",
    ]
    return Vocab(tokens, min_freq=1)


def test_build_embedding_matrix_without_pretrained():
    vocab = _sample_vocab()
    mat1, stats1 = build_embedding_matrix(vocab, kv=None, dim=16, seed=42)
    mat2, _ = build_embedding_matrix(vocab, kv=None, dim=16, seed=42)

    assert mat1.shape == (len(vocab), 16)
    assert mat1.dtype == np.float32
    assert np.all(mat1[vocab.pad_id] == 0.0)
    assert not np.all(mat1[vocab.unk_id] == 0.0)
    assert np.array_equal(mat1, mat2)
    assert stats1 == {"vocab": len(vocab), "found": 0, "coverage": 0.0}


def test_train_word2vec_and_build_embedding_matrix_and_load(tmp_path):
    vocab = _sample_vocab()
    sentences = [
        ["Hà_Nội", "là", "thủ_đô", "của", "Việt_Nam"],
        ["apple", "ra_mắt", "sản_phẩm", "mới"],
    ] * 5
    kv = train_word2vec(sentences, dim=12, window=3, min_count=1, epochs=5, workers=1)

    mat, stats = build_embedding_matrix(vocab, kv=kv, dim=12, seed=123)
    assert mat.shape == (len(vocab), 12)
    assert mat.dtype == np.float32
    assert np.all(mat[vocab.pad_id] == 0.0)

    # Exact vector copy & lowercase fallback ("Apple" -> "apple")
    assert np.allclose(mat[vocab.get("Hà_Nội")], kv["Hà_Nội"])
    assert np.allclose(mat[vocab.get("Việt_Nam")], kv["Việt_Nam"])
    assert "Apple" not in kv.key_to_index
    assert np.allclose(mat[vocab.get("Apple")], kv["apple"])

    # Coverage math: 3 found (Hà_Nội, Việt_Nam, Apple) out of len(vocab) - 2
    assert stats["vocab"] == len(vocab)
    assert stats["found"] == 3
    assert stats["coverage"] == pytest.approx(3 / (len(vocab) - 2))

    # Dimension mismatch raises AssertionError
    with pytest.raises(AssertionError, match="dim mismatch"):
        build_embedding_matrix(vocab, kv=kv, dim=24)

    # load_pretrained roundtrip (.vec text format)
    vec_path = tmp_path / "w2v.vec"
    kv.save_word2vec_format(str(vec_path), binary=False)
    loaded = load_pretrained(str(vec_path), binary=False)
    assert loaded.vector_size == 12
    assert np.allclose(loaded["Hà_Nội"], kv["Hà_Nội"], atol=1e-5)


def test_inspect_coverage_ordering_and_none():
    vocab = _sample_vocab()

    # When kv is None
    info_none = inspect_coverage(vocab, kv=None, top_k=3)
    assert info_none["vocab"] == len(vocab)
    assert info_none["found"] == 0
    assert info_none["coverage"] == 0.0
    assert info_none["oov_count"] == len(vocab) - 2
    assert info_none["top_oov"] == [("cực_hiếm", 5), ("Apple", 4), ("Hà_Nội", 3)]

    # With trained Word2Vec
    sentences = [["Hà_Nội", "Việt_Nam", "apple"]] * 3
    kv = train_word2vec(sentences, dim=8, window=2, min_count=1, epochs=3, workers=1)
    info = inspect_coverage(vocab, kv=kv, top_k=10)
    assert info["vocab"] == len(vocab)
    assert info["found"] == 3
    assert info["coverage"] == pytest.approx(3 / (len(vocab) - 2))
    assert info["oov_count"] == 2
    assert info["top_oov"] == [("cực_hiếm", 5), ("hiếm_gặp", 1)]
    oov_tokens = {tok for tok, _ in info["top_oov"]}
    assert PAD not in oov_tokens and UNK not in oov_tokens

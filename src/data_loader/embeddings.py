from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING, Tuple
import numpy as np

if TYPE_CHECKING:
    from gensim.models import KeyedVectors

from .conll_dataset import Vocab


def load_pretrained(path: str, binary: bool = False) -> "KeyedVectors":
    """Đọc file .txt/.vec (binary=False) hoặc .bin (binary=True) dạng word2vec."""
    from gensim.models import KeyedVectors

    return KeyedVectors.load_word2vec_format(path, binary=binary)


def train_word2vec(
    sentences: List[List[str]],
    dim: int = 300,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
    sg: int = 1,
    workers: int = 4,
) -> "KeyedVectors":
    """Tự huấn luyện Word2Vec (sg=1: skip-gram). sentences là list các câu đã tách token."""
    from gensim.models import Word2Vec

    model = Word2Vec(
        sentences=sentences,
        vector_size=dim,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
    )
    return model.wv


def build_embedding_matrix(
    vocab: Vocab,
    kv: KeyedVectors | None,
    dim: int = 300,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Tạo ma trận embedding [len(vocab), dim] và tính tỷ lệ bao phủ (coverage).
    - PAD: vector 0.
    - Từ có trong kv: lấy vector pre-trained (thử dạng gốc, rồi lowercase).
    - Từ không có (OOV): khởi tạo đều ngẫu nhiên [-sqrt(3/d), +sqrt(3/d)] (Xavier/He style).
    """
    rng = np.random.default_rng(seed)
    scale = np.sqrt(3.0 / dim)
    mat = rng.uniform(-scale, scale, size=(len(vocab), dim)).astype("float32")
    mat[vocab.pad_id] = 0.0

    hit = 0
    if kv is not None:
        assert kv.vector_size == dim, f"dim mismatch: {kv.vector_size} vs {dim}"
        for tok, idx in vocab.stoi.items():
            if idx in (vocab.pad_id, vocab.unk_id):
                continue
            for cand in (tok, tok.lower()):
                if cand in kv.key_to_index:
                    mat[idx] = kv[cand]
                    hit += 1
                    break

    denom = max(1, len(vocab) - 2)  # trừ PAD và UNK
    stats = {
        "vocab": len(vocab),
        "found": hit,
        "coverage": hit / denom,
    }
    return mat, stats


def inspect_coverage(
    vocab: Vocab,
    kv: KeyedVectors | None,
    top_k: int = 20,
) -> Dict[str, Any]:
    """
    Thống kê tỷ lệ bao phủ của KeyedVectors trên vocab và liệt kê top_k từ OOV thường gặp nhất
    (loại trừ PAD/UNK), kiểm tra cả dạng gốc và lowercase giống build_embedding_matrix.
    """
    hit = 0
    oov_list: List[Tuple[str, int]] = []

    for tok, idx in vocab.stoi.items():
        if idx in (vocab.pad_id, vocab.unk_id):
            continue
        found = False
        if kv is not None:
            for cand in (tok, tok.lower()):
                if cand in kv.key_to_index:
                    found = True
                    break
        if found:
            hit += 1
        else:
            oov_list.append((tok, int(vocab.freq.get(tok, 0))))

    oov_list.sort(key=lambda item: (-item[1], item[0]))
    top_oov = oov_list[: max(0, top_k)]
    denom = max(1, len(vocab) - 2)
    coverage = 0.0 if kv is None else hit / denom
    return {
        "vocab": len(vocab),
        "found": hit,
        "coverage": coverage,
        "oov_count": len(oov_list),
        "top_oov": top_oov,
    }

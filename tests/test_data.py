import pytest
import torch
from src.data_loader.conll_dataset import (
    PAD,
    UNK,
    NERDataset,
    Vocab,
    build_vocabs,
    iob1_to_iob2,
    make_collate,
    make_loader,
    normalize_text,
)


def test_iob1_to_iob2():
    # Trường hợp bắt đầu bằng I- -> đổi sang B-
    assert iob1_to_iob2(["I-PER", "I-PER", "O", "I-LOC"]) == ["B-PER", "I-PER", "O", "B-LOC"]
    # Idempotent: dữ liệu đã chuẩn IOB2 không bị thay đổi
    assert iob1_to_iob2(["B-PER", "I-PER"]) == ["B-PER", "I-PER"]
    # Đổi loại thực thể mà không có O ngăn cách
    assert iob1_to_iob2(["I-PER", "I-ORG"]) == ["B-PER", "B-ORG"]
    # Dãy O thuần túy
    assert iob1_to_iob2(["O", "O", "O"]) == ["O", "O", "O"]


def test_nfc():
    nfd = "Vie\u0323\u0302t"  # 'Việt' dạng tổ hợp (NFD)
    assert normalize_text(nfd) == "Việt"
    assert normalize_text("  Hà_Nội   \n") == "Hà_Nội"


def test_vocab_properties():
    train_data = [
        (["Hà_Nội", "là", "thủ_đô"], ["B-LOC", "O", "O"]),
        (["Nguyễn_Văn_A", "ở", "Hà_Nội"], ["B-PER", "O", "B-LOC"]),
    ]
    wv, cv, tag2id, id2tag = build_vocabs(train_data, lower_words=True)

    # Kiểm tra token đặc biệt
    assert wv.pad_id == 0
    assert wv.unk_id == 1
    assert wv.itos[0] == PAD
    assert wv.itos[1] == UNK

    # Kiểm tra tag O luôn là 0
    assert tag2id["O"] == 0
    assert id2tag[0] == "O"

    # Kiểm tra tra từ không có -> UNK
    assert wv.get("từ_lạ_chưa_từng_thấy") == wv.unk_id

    # Kiểm tra from_itos
    reconstructed_wv = Vocab.from_itos(wv.itos)
    assert len(reconstructed_wv) == len(wv)
    assert reconstructed_wv.itos == wv.itos
    assert reconstructed_wv.get("hà_nội") == wv.get("hà_nội")


def test_dataset_and_collate():
    train_data = [
        (["Nguyễn_Văn_A", "ở", "Hà_Nội"], ["B-PER", "O", "B-LOC"]),
        (["Việt_Nam"], ["B-LOC"]),
    ]
    wv, cv, tag2id, _ = build_vocabs(train_data, lower_words=True)
    ds = NERDataset(train_data, wv, cv, tag2id, lower_words=True, max_word_len=40)
    assert len(ds) == 2

    loader = make_loader(ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))

    # Kiểm tra keys và shapes
    assert set(batch.keys()) == {"words", "chars", "tags", "mask", "lengths"}
    assert batch["words"].shape == (2, 3)  # Câu 1 dài 3, câu 2 dài 1 -> pad về 3
    assert batch["tags"].shape == (2, 3)
    assert batch["mask"].shape == (2, 3)
    assert batch["lengths"].tolist() == [3, 1]

    # Kiểm tra mask khớp chính xác với lengths
    assert (batch["mask"].sum(dim=1) == batch["lengths"]).all()

    # Kiểm tra vị trí padding có giá trị 0
    assert batch["words"][1, 1].item() == wv.pad_id
    assert batch["words"][1, 2].item() == wv.pad_id
    assert batch["tags"][1, 1].item() == 0  # pad_tag default = 0
    assert batch["mask"][1, 0].item() is True
    assert batch["mask"][1, 1].item() is False
    assert batch["mask"][1, 2].item() is False

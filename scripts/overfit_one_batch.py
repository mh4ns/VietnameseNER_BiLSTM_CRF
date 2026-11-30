import argparse
import sys
from pathlib import Path

# Đảm bảo root project nằm trong sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.data_loader.conll_dataset import (
    NERDataset,
    build_vocabs,
    make_loader,
    read_conll,
)
from src.models.bilstm_crf.model import BiLSTMCRF


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra overfit 1 batch nhỏ để debug mô hình")
    parser.add_argument("--data", default="data/processed/word/train.conll", help="Đường dẫn file dữ liệu train")
    parser.add_argument("--batch_size", type=int, default=8, help="Kích thước batch (ví dụ 8 câu)")
    parser.add_argument("--steps", type=int, default=300, help="Số bước gradient descent")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    args = parser.parse_args()

    torch.manual_seed(42)

    # Nếu không tìm thấy file train thật, dùng dữ liệu giả lập mẫu để test sanity
    try:
        sents = read_conll(args.data)
        if len(sents) < args.batch_size:
            raise ValueError(f"Dữ liệu có ít hơn {args.batch_size} câu.")
        sents = sents[: args.batch_size]
        print(f"Lấy {len(sents)} câu đầu tiên từ {args.data}")
    except Exception as e:
        print(f"Không thể đọc từ {args.data} ({e}). Dùng dữ liệu mẫu 4 câu:")
        sents = [
            (["Nguyễn_Văn_A", "sinh_sống", "tại", "Hà_Nội", "từ", "năm", "2010"], ["B-PER", "O", "O", "B-LOC", "O", "O", "O"]),
            (["Trường", "Đại_học", "Bách_Khoa", "ở", "Hà_Nội"], ["B-ORG", "I-ORG", "I-ORG", "O", "B-LOC"]),
            (["Việt_Nam", "và", "Nhật_Bản", "hợp_tác", "toàn_diện"], ["B-LOC", "O", "B-LOC", "O", "O"]),
            (["Giáo_sư", "Ngô_Bảo_Châu", "nhận", "giải_thưởng", "Fields"], ["O", "B-PER", "O", "O", "B-MISC"]),
        ]

    wv, cv, tag2id, id2tag = build_vocabs(sents, lower_words=True)
    ds = NERDataset(sents, wv, cv, tag2id, lower_words=True)
    loader = make_loader(ds, batch_size=len(sents), shuffle=False)
    batch = next(iter(loader))

    print(f"Vocab sizes: words={len(wv)}, chars={len(cv)}, tags={len(tag2id)}")
    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=64,
        char_dim=20,
        char_filters=30,
        char_dropout=0.0,
        hidden=64,
        num_layers=1,
        dropout=0.0,
        word_dropout=0.0,  # tắt dropout để hội tụ nhanh trên 1 batch
        id_to_tag=id2tag,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("\n--- Bắt đầu Overfit 1 Batch ---")
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        loss = model.loss(batch)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            print(f"Step {step:03d}/{args.steps} | Loss: {loss.item():.4f}")

    print("\n--- Kiểm tra dự đoán trên câu đầu tiên ---")
    model.eval()
    preds = model.predict(batch)
    tokens, true_tags = sents[0]
    pred_tags = [id2tag[i] for i in preds[0]]

    print(f"{'Token':<18} | {'True Tag':<10} | {'Pred Tag':<10} | {'Match':<5}")
    print("-" * 50)
    for tok, tt, pt in zip(tokens, true_tags, pred_tags):
        match = "✓" if tt == pt else "✗"
        print(f"{tok:<18} | {tt:<10} | {pt:<10} | {match:<5}")

    if loss.item() < 0.1 and true_tags == pred_tags:
        print("\n✅ THÀNH CÔNG: Mô hình overfit hoàn hảo trên 1 batch (Loss < 0.1 và 100% nhãn khớp).")
    else:
        print(f"\n⚠️ CẢNH BÁO: Loss còn cao ({loss.item():.4f}) hoặc có nhãn lệch.")


if __name__ == "__main__":
    main()

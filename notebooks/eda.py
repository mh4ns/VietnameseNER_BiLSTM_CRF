from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader.conll_dataset import read_conll


def analyze_split(name: str, path: Path):
    sents = read_conll(path)
    num_sents = len(sents)
    lengths = [len(toks) for toks, _ in sents]
    all_tokens = [tok for toks, _ in sents for tok in toks]
    all_tags = [t for _, ts in sents for t in ts]

    tag_counter = Counter(all_tags)
    entity_tags = {t: c for t, c in tag_counter.items() if t != "O"}

    print(f"\n=======================================================")
    print(f"📊 THỐNG KÊ TẬP DỮ LIỆU: {name.upper()} ({path.relative_to(ROOT_DIR)})")
    print(f"=======================================================")
    print(f"• Số câu (Sentences):           {num_sents:,}")
    print(f"• Tổng số token (Tokens):       {len(all_tokens):,}")
    print(f"• Từ vựng duy nhất (Vocab size):{len(set(tok.lower() for tok in all_tokens)):,}")
    print(f"• Độ dài câu trung bình (Mean): {np.mean(lengths):.2f}")
    print(f"• Độ dài câu trung vị (Median): {np.median(lengths):.1f}")
    print(f"• Độ dài câu 95th percentile:   {np.percentile(lengths, 95):.1f}")
    print(f"• Độ dài câu lớn nhất (Max):    {max(lengths)}")
    print(f"• Số câu dài > 100 tokens:      {sum(1 for l in lengths if l > 100)} ({sum(1 for l in lengths if l > 100)/num_sents*100:.2f}%)")

    print(f"\n🏷️  Phân bố nhãn thực thể (Entity Tags - Không tính 'O'):")
    print(f"   Tổng nhãn 'O': {tag_counter['O']:,} ({tag_counter['O']/len(all_tags)*100:.2f}%)")
    for t, c in sorted(entity_tags.items(), key=lambda x: -x[1]):
        pct = c / len(all_tags) * 100
        print(f"   - {t:<28}: {c:>6,} ({pct:>5.2f}%)")

    # Kiểm tra tính hợp lệ BIO
    invalid_transitions = 0
    for toks, tags in sents:
        prev = "O"
        for t in tags:
            if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
                invalid_transitions += 1
            prev = t
    print(f"\n🛡️  Kiểm tra BIO: Số chuyển tiếp I- không hợp lệ = {invalid_transitions}")

    return {
        "sents": num_sents,
        "tokens": len(all_tokens),
        "lengths": lengths,
        "tags": tag_counter,
    }


def main():
    print("=== PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) PHONER_COVID19 ===")
    data_dir = ROOT_DIR / "data" / "processed" / "word"

    tr_stat = analyze_split("Train (Word-level)", data_dir / "train.conll")
    dv_stat = analyze_split("Dev (Word-level)", data_dir / "dev.conll")
    te_stat = analyze_split("Test (Word-level)", data_dir / "test.conll")

    # Tính OOV rate của Dev và Test so với Train
    train_sents = read_conll(data_dir / "train.conll")
    train_vocab = {t.lower() for toks, _ in train_sents for t in toks}

    for split_name, path in [("Dev", data_dir / "dev.conll"), ("Test", data_dir / "test.conll")]:
        sents = read_conll(path)
        tokens = [t.lower() for toks, _ in sents for t in toks]
        oov_tokens = [t for t in tokens if t not in train_vocab]
        oov_rate = len(oov_tokens) / len(tokens) * 100
        print(f"\n🔍 Tỉ lệ từ ngoài từ vựng (OOV rate) của tập {split_name} so với Train:")
        print(f"   {len(oov_tokens):,} / {len(tokens):,} tokens ({oov_rate:.2f}%)")


if __name__ == "__main__":
    main()

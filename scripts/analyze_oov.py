from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import AbstractSet, Any, Dict, List, Sequence, Tuple

# Đảm bảo root project nằm trong sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from seqeval.scheme import Entities, IOB2

from src.data_loader.conll_dataset import read_conll


def parse_prediction_file(path: str) -> List[List[Tuple[str, str, str]]]:
    sentences: List[List[Tuple[str, str, str]]] = []
    cur: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                if cur:
                    sentences.append(cur)
                    cur = []
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                cur.append((parts[0], parts[1], parts[2]))
    if cur:
        sentences.append(cur)
    return sentences


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gold_count": tp + fn,
        "pred_count": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compute_oov_metrics(
    pred_sents: Sequence[Sequence[Tuple[str, str, str]]],
    train_vocab: AbstractSet[str],
    lower: bool = True,
) -> Dict[str, Any]:
    """
    Phân hoạch chính xác từng entity span (gold và pred) thành In-Vocab hoặc OOV
    bằng seqeval.scheme.Entities(scheme=IOB2, suffix=False).
    Lưu ý: Entity.end trong seqeval là chỉ số EXCLUSIVE (tokens[e.start:e.end]).
    """
    if not pred_sents:
        empty = _prf(0, 0, 0)
        return {
            "overall": dict(empty),
            "in_vocab": dict(empty),
            "oov": dict(empty),
            "total_gold_entities": 0,
            "in_vocab_gold_entities": 0,
            "oov_gold_entities": 0,
            "oov_entity_ratio": 0.0,
        }

    all_true = [[item[1] for item in sent] for sent in pred_sents]
    all_pred = [[item[2] for item in sent] for sent in pred_sents]

    gold_entities_per_sent = Entities(all_true, scheme=IOB2, suffix=False).entities
    pred_entities_per_sent = Entities(all_pred, scheme=IOB2, suffix=False).entities

    tp_in = fp_in = fn_in = 0
    tp_oov = fp_oov = fn_oov = 0

    for sent, gold_ents, pred_ents in zip(pred_sents, gold_entities_per_sent, pred_entities_per_sent):
        tokens = [item[0] for item in sent]
        gold_spans = {(e.tag, e.start, e.end) for e in gold_ents}
        pred_spans = {(e.tag, e.start, e.end) for e in pred_ents}

        def is_oov_span(span: Tuple[str, int, int]) -> bool:
            _, start, end = span
            return any(
                (tokens[i].lower() if lower else tokens[i]) not in train_vocab
                for i in range(start, end)
            )

        gold_oov = {s for s in gold_spans if is_oov_span(s)}
        gold_in = gold_spans - gold_oov
        pred_oov = {s for s in pred_spans if is_oov_span(s)}
        pred_in = pred_spans - pred_oov

        tp_in += len(gold_in & pred_in)
        fp_in += len(pred_in - gold_in)
        fn_in += len(gold_in - pred_in)

        tp_oov += len(gold_oov & pred_oov)
        fp_oov += len(pred_oov - gold_oov)
        fn_oov += len(gold_oov - pred_oov)

    overall = _prf(tp_in + tp_oov, fp_in + fp_oov, fn_in + fn_oov)
    in_vocab = _prf(tp_in, fp_in, fn_in)
    oov = _prf(tp_oov, fp_oov, fn_oov)

    total_gold = overall["gold_count"]
    oov_gold = oov["gold_count"]
    return {
        "overall": overall,
        "in_vocab": in_vocab,
        "oov": oov,
        "total_gold_entities": total_gold,
        "in_vocab_gold_entities": in_vocab["gold_count"],
        "oov_gold_entities": oov_gold,
        "oov_entity_ratio": oov_gold / max(1, total_gold),
    }


def main():
    parser = argparse.ArgumentParser(description="Phân tích chất lượng mô hình trên từ OOV vs In-Vocab")
    parser.add_argument("--pred", default="checkpoints/bilstm_crf/test_pred.tsv", help="File dự đoán test_pred.tsv")
    parser.add_argument("--train", default="data/processed/word/train.conll", help="File tập train")
    parser.add_argument(
        "--lower",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="So sánh từ lowercase",
    )
    args = parser.parse_args()

    pred_path = Path(args.pred)
    if not pred_path.exists():
        print(f"Lỗi: Không tìm thấy file {pred_path}. Hãy chạy huấn luyện trước.")
        return

    train_path = Path(args.train)
    if not train_path.exists():
        print(f"Lỗi: Không tìm thấy file {train_path}.")
        return

    train_sents = read_conll(train_path)
    train_vocab = {
        tok.lower() if args.lower else tok
        for toks, _ in train_sents
        for tok in toks
    }
    print(f"Tập từ vựng train: {len(train_vocab)} từ duy nhất.")

    pred_sents = parse_prediction_file(str(pred_path))
    print(f"Tập test: {len(pred_sents)} câu.")

    metrics = compute_oov_metrics(pred_sents, train_vocab, lower=args.lower)
    ov = metrics["overall"]
    iv = metrics["in_vocab"]
    oo = metrics["oov"]

    print("\n" + "=" * 78)
    print(f"{'Tập đánh giá':<26} | {'Gold':<7} | {'Pred':<7} | {'P':<8} | {'R':<8} | {'F1 (Strict)':<10}")
    print("=" * 78)
    for label, m in [
        ("Toàn bộ tập Test", ov),
        ("Thực thể In-Vocab (100%)", iv),
        ("Thực thể chứa OOV (>=1)", oo),
    ]:
        print(
            f"{label:<26} | {m['gold_count']:<7} | {m['pred_count']:<7} | "
            f"{m['precision']*100:>6.2f}% | {m['recall']*100:>6.2f}% | {m['f1']*100:>8.2f}%"
        )
    print("=" * 78)
    print(f"\nPhần trăm thực thể OOV: {metrics['oov_entity_ratio'] * 100:.2f}%")
    print("Nhận xét: Khoảng cách giữa In-Vocab F1 và OOV F1 phản ánh trực tiếp sự đóng góp")
    print("của nhánh Character Embedding (Char-CNN / Char-BiLSTM) trong việc cứu các từ lạ.")


if __name__ == "__main__":
    main()

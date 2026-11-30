from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2


def compute_span_metrics(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    digits: int = 4,
) -> Dict[str, Any]:
    """
    Tính Span-level F1 (strict match) theo chuẩn IOB2 bằng seqeval.
    Một thực thể chỉ được tính là đúng nếu khớp cả ranh giới và nhãn.
    """
    p = precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    r = recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    f1 = f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, digits=digits, zero_division=0
    )

    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "report": report,
    }


def evaluate_prediction_file(file_path: str | Path) -> Dict[str, Any]:
    """
    Đọc file dự đoán theo quy chuẩn nhóm: mỗi dòng gồm 'Token \t True_Tag \t Pred_Tag',
    dòng trống ngăn cách các câu.
    """
    y_true: List[List[str]] = []
    y_pred: List[List[str]] = []

    cur_true: List[str] = []
    cur_pred: List[str] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if cur_true:
                    y_true.append(cur_true)
                    y_pred.append(cur_pred)
                    cur_true, cur_pred = [], []
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                cur_true.append(parts[1])
                cur_pred.append(parts[2])

    if cur_true:
        y_true.append(cur_true)
        y_pred.append(cur_pred)

    return compute_span_metrics(y_true, y_pred)

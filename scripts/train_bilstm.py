import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

# Đảm bảo root project nằm trong sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml
from tqdm import tqdm

from src.data_loader.conll_dataset import (
    NERDataset,
    build_vocabs,
    make_loader,
    read_conll,
)
from src.data_loader.embeddings import build_embedding_matrix, load_pretrained
from src.evaluation.metrics import compute_span_metrics
from src.models.bilstm_crf.model import BiLSTMCRF


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, loader, id_to_tag, device):
    model.eval()
    y_true, y_pred = [], []
    n_sents = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model.predict(batch)
        n_sents += len(preds)
        for b, p in enumerate(preds):
            n = len(p)
            y_true.append([id_to_tag[i] for i in batch["tags"][b, :n].tolist()])
            y_pred.append([id_to_tag[i] for i in p])
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_latency_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_sents)
    metrics = compute_span_metrics(y_true, y_pred, digits=4)
    return metrics, y_true, y_pred, avg_latency_ms


def main(
    cfg_path: str,
    seed: Optional[int] = None,
    out_dir: Optional[str] = None,
    epochs: Optional[int] = None,
):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if seed is not None:
        cfg["train"]["seed"] = int(seed)
    if out_dir is not None:
        cfg["train"]["out_dir"] = str(out_dir)
    if epochs is not None:
        cfg["train"]["epochs"] = int(epochs)

    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    d = cfg["data"]
    train, dev, test = (read_conll(d[k]) for k in ("train", "dev", "test"))
    print(f"Loaded datasets: train={len(train)}, dev={len(dev)}, test={len(test)} sentences")

    wv, cv, tag2id, id2tag = build_vocabs(train, lower_words=d["lower_words"])
    print(f"Vocab sizes: word={len(wv)}, char={len(cv)}, tags={len(tag2id)} ({list(tag2id.keys())})")

    e = cfg["embedding"]
    if e.get("path"):
        print(f"Loading pretrained embeddings from {e['path']}...")
        kv = load_pretrained(e["path"], e.get("binary", False))
        emb, stats = build_embedding_matrix(wv, kv, e["dim"], seed=cfg["train"]["seed"])
        print(f"Embedding coverage: {stats['found']}/{stats['vocab']} ({stats['coverage']*100:.2f}%)")
    else:
        emb, _ = build_embedding_matrix(wv, None, e["dim"], seed=cfg["train"]["seed"])

    def make_dl(sents, shuffle):
        ds = NERDataset(sents, wv, cv, tag2id, d["lower_words"], d["max_word_len"])
        return make_loader(ds, cfg["train"]["batch_size"], shuffle)

    tr_loader = make_dl(train, True)
    dv_loader = make_dl(dev, False)
    te_loader = make_dl(test, False)

    m = cfg["model"]
    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=e["dim"],
        emb_matrix=emb,
        freeze_emb=e.get("freeze", False),
        char_dim=m.get("char_dim", 30),
        char_filters=m.get("char_filters", 50),
        use_char=m.get("use_char", True),
        char_encoder_type=m.get("char_encoder_type", "cnn"),
        char_dropout=m.get("char_dropout", 0.5),
        hidden=m.get("hidden", 256),
        num_layers=m.get("num_layers", 2),
        dropout=m.get("dropout", 0.33),
        word_dropout=m.get("word_dropout", 0.05),
        use_crf=m.get("use_crf", True),
        constrain_bio=m.get("constrain_bio", False),
        id_to_tag=id2tag,
    ).to(device)

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["train"]["lr"],
    )

    out = Path(cfg["train"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best_f1, bad_epochs = -1.0, 0
    history = []

    print("--- Bắt đầu huấn luyện BiLSTM-CRF ---")
    for ep in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        tot_loss = 0.0
        for batch in tqdm(tr_loader, desc=f"Epoch {ep:02d}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
            opt.step()
            tot_loss += loss.item()

        dev_metrics, _, _, _ = evaluate(model, dv_loader, id2tag, device)
        dev_f1 = dev_metrics["f1"]
        avg_loss = tot_loss / max(1, len(tr_loader))
        history.append({"epoch": ep, "train_loss": avg_loss, "dev_f1": dev_f1})
        print(f"Epoch {ep:02d} | Train Loss: {avg_loss:.4f} | Dev F1: {dev_f1:.4f}")

        # Lưu trọng số đầy đủ của epoch cuối cùng/epoch mới nhất
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": ep,
                "train_loss": avg_loss,
                "dev_f1": dev_f1,
                "cfg": cfg,
                "word_vocab": list(wv.itos),
                "char_vocab": list(cv.itos),
                "tag_to_id": dict(tag2id),
                "id_to_tag": {int(k): str(v) for k, v in id2tag.items()},
            },
            out / "latest.pt",
        )

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            bad_epochs = 0
            # Chỉ lưu pure Python primitives + tensors để weights_only=True hoạt động an toàn
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "word_vocab": list(wv.itos),
                    "char_vocab": list(cv.itos),
                    "tag_to_id": dict(tag2id),
                    "id_to_tag": {int(k): str(v) for k, v in id2tag.items()},
                },
                out / "best.pt",
            )
            print(f"  -> Lưu checkpoint mới tốt nhất (Dev F1 = {best_f1:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["train"]["patience"]:
                print(f"Early stopping kích hoạt sau {ep} epochs (Dev F1 không cải thiện {bad_epochs} lần).")
                break

    # Đánh giá trên tập test bằng checkpoint tốt nhất
    print("--- Đánh giá trên tập Test bằng checkpoint tốt nhất ---")
    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test_metrics, y_true, y_pred, avg_latency_ms = evaluate(model, te_loader, id2tag, device)
    print(
        f"Kết quả cuối: Best Dev F1 = {best_f1:.4f} | "
        f"Test P = {test_metrics['precision']:.4f} | "
        f"Test R = {test_metrics['recall']:.4f} | "
        f"Test F1 (Strict) = {test_metrics['f1']:.4f} | "
        f"Latency = {avg_latency_ms:.3f} ms/sent"
    )
    print("\nBáo cáo phân loại chi tiết (Classification Report):")
    print(test_metrics["report"])

    # Lưu file dự đoán theo quy chuẩn nhóm: Token \t True \t Pred
    pred_path = out / "test_pred.tsv"
    with open(pred_path, "w", encoding="utf-8") as f:
        for (toks, _), t, p in zip(test, y_true, y_pred):
            for tok, true_t, pred_t in zip(toks, t, p):
                f.write(f"{tok}\t{true_t}\t{pred_t}\n")
            f.write("\n")
    print(f"Đã lưu kết quả dự đoán test tại: {pred_path}")

    metrics_payload = {
        "best_dev_f1": float(best_f1),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_f1": float(test_metrics["f1"]),
        "avg_latency_ms": float(avg_latency_ms),
        "history": history,
        "cfg": cfg,
    }
    metrics_path = out / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu metrics tại: {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình BiLSTM-CRF cho NER")
    parser.add_argument("--config", default="configs/bilstm_crf.yaml", help="Đường dẫn file config YAML")
    parser.add_argument("--seed", type=int, default=None, help="Override train.seed trong config")
    parser.add_argument("--out_dir", type=str, default=None, help="Override train.out_dir trong config")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs trong config")
    args = parser.parse_args()
    main(args.config, seed=args.seed, out_dir=args.out_dir, epochs=args.epochs)

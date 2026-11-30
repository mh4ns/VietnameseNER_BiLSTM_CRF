import pytest
import torch
from seqeval.metrics import f1_score
from seqeval.scheme import IOB2

from scripts.analyze_oov import compute_oov_metrics, parse_prediction_file
from src.data_loader.conll_dataset import build_vocabs
from src.evaluation import compute_span_metrics, evaluate_prediction_file
from src.models.bilstm_crf import BiLSTMCRF, BiLSTMCRFPredictor


def test_compute_span_metrics_and_zero_division():
    y_true = [["B-PER", "I-PER", "O", "B-LOC"]]
    y_pred = [["B-PER", "I-PER", "O", "O"]]
    m = compute_span_metrics(y_true, y_pred)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert "PER" in m["report"]

    # Toàn bộ dự đoán đều là 'O' -> precision/recall/f1 đều = 0.0 không báo lỗi chia 0
    m_zero = compute_span_metrics([["B-PER", "O"]], [["O", "O"]])
    assert m_zero["precision"] == 0.0
    assert m_zero["recall"] == 0.0
    assert m_zero["f1"] == 0.0


def test_evaluate_prediction_file(tmp_path):
    tsv_path = tmp_path / "preds.tsv"
    tsv_path.write_text(
        "Hà_Nội\tB-LOC\tB-LOC\n"
        "là\tO\tO\n"
        "thủ_đô\tO\tO\n\n"
        "FPT\tB-ORG\tB-PER\n"
        "Software\tI-ORG\tI-PER\n",
        encoding="utf-8",
    )
    m = evaluate_prediction_file(tsv_path)
    # 1 đúng (Hà_Nội), 1 sai nhãn (FPT Software) -> P=0.5, R=0.5, F1=0.5
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)


def test_compute_oov_metrics_no_double_counting_and_exact_seqeval_match():
    # Kiểm tra kỹ trường hợp False Positive trên token có nhãn thật là 'O':
    # - Từ in-vocab "công_ty" bị đoán nhầm thành B-ORG -> chỉ tính FP cho In-Vocab
    # - Từ OOV "zalo_pay" bị đoán nhầm thành B-ORG -> chỉ tính FP cho OOV
    # - Thực thể multi-token ["bệnh_viện", "chợ_rẫy_mới"] có 1 từ OOV -> thuộc OOV
    pred_sents = [
        [
            ("hà_nội", "B-LOC", "B-LOC"),       # TP In-Vocab
            ("công_ty", "O", "B-ORG"),          # FP In-Vocab
            ("zalo_pay", "O", "B-ORG"),         # FP OOV
            ("bệnh_viện", "B-LOC", "B-LOC"),    # TP OOV (vì token sau OOV)
            ("chợ_rẫy_mới", "I-LOC", "I-LOC"),
            ("vinfast", "B-ORG", "O"),          # FN OOV
        ],
        [
            ("việt_nam", "B-LOC", "B-LOC"),     # TP In-Vocab
            ("đà_nẵng", "B-LOC", "O"),          # FN In-Vocab
        ],
    ]
    train_vocab = {"hà_nội", "công_ty", "bệnh_viện", "việt_nam", "đà_nẵng"}

    res = compute_oov_metrics(pred_sents, train_vocab, lower=True)
    ov = res["overall"]
    iv = res["in_vocab"]
    oo = res["oov"]

    # In-Vocab: TP=2 (hà_nội, việt_nam), FP=1 (công_ty), FN=1 (đà_nẵng)
    assert iv["tp"] == 2 and iv["fp"] == 1 and iv["fn"] == 1
    # OOV: TP=1 (bệnh_viện chợ_rẫy_mới), FP=1 (zalo_pay), FN=1 (vinfast)
    assert oo["tp"] == 1 and oo["fp"] == 1 and oo["fn"] == 1

    # Không đếm trùng FP/FN: Tổng In-Vocab + OOV phải khớp chính xác Overall
    assert iv["tp"] + oo["tp"] == ov["tp"]
    assert iv["fp"] + oo["fp"] == ov["fp"]
    assert iv["fn"] + oo["fn"] == ov["fn"]

    # Overall F1 phải khớp seqeval strict IOB2 tới 1e-6
    y_true = [[t for _, t, _ in s] for s in pred_sents]
    y_pred = [[p for _, _, p in s] for s in pred_sents]
    seqeval_f1 = f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)
    assert abs(ov["f1"] - seqeval_f1) < 1e-6

    # Kiểm tra roundtrip với parse_prediction_file
    assert res["total_gold_entities"] == 5
    assert res["in_vocab_gold_entities"] == 3
    assert res["oov_gold_entities"] == 2
    assert res["oov_entity_ratio"] == pytest.approx(2 / 5)


def test_predictor_save_load_and_predict_entities(tmp_path):
    torch.manual_seed(7)
    train_sents = [
        (["Nguyễn_Văn_A", "làm", "tại", "Hà_Nội"], ["B-PER", "O", "O", "B-LOC"]),
        (["Bệnh_viện", "Chợ_Rẫy", "ở", "TP_HCM"], ["B-ORG", "I-ORG", "O", "B-LOC"]),
    ]
    wv, cv, tag2id, id2tag = build_vocabs(train_sents, lower_words=True)

    cfg = {
        "data": {"lower_words": True, "max_word_len": 25},
        "embedding": {"dim": 16},
        "model": {
            "use_char": True,
            "char_dim": 8,
            "char_filters": 12,
            "char_encoder_type": "cnn",
            "char_dropout": 0.2,
            "hidden": 16,
            "num_layers": 1,
            "use_crf": True,
            "constrain_bio": True,
        },
    }

    model = BiLSTMCRF(
        vocab_size=len(wv),
        num_tags=len(tag2id),
        n_chars=len(cv),
        word_dim=16,
        char_dim=8,
        char_filters=12,
        char_dropout=0.2,
        hidden=16,
        num_layers=1,
        dropout=0.0,
        word_dropout=0.0,
        use_crf=True,
        constrain_bio=True,
        id_to_tag=id2tag,
    )

    ckpt_path = tmp_path / "best.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg,
            "word_vocab": list(wv.itos),
            "char_vocab": list(cv.itos),
            "tag_to_id": dict(tag2id),
            "id_to_tag": dict(id2tag),
        },
        ckpt_path,
    )

    predictor = BiLSTMCRFPredictor(
        ckpt_path,
        device="cpu",
        segmenter=lambda text: text.split(),
    )
    assert predictor.max_word_len == 25

    # Kiểm tra predict trả về cặp (token, tag) hợp lệ
    text = "Nguyễn_Văn_A làm tại Hà_Nội"
    tok_tags = predictor.predict(text)
    assert len(tok_tags) == 4
    assert all(tag in tag2id for _, tag in tok_tags)

    # Kiểm tra predict_entities gộp span chuẩn xác với Entity.end exclusive
    entities = predictor.predict_entities(text)
    assert isinstance(entities, list)
    tokens = text.split()
    for ent in entities:
        assert set(ent.keys()) == {"text", "label", "start", "end"}
        assert ent["text"] == " ".join(tokens[ent["start"] : ent["end"]])
        assert 0 <= ent["start"] < ent["end"] <= len(tokens)

    # Kiểm tra câu rỗng
    assert predictor.predict("   ") == []
    assert predictor.predict_entities("   ") == []

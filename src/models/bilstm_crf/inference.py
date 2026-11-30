from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import torch
from seqeval.scheme import Entities, IOB2

from src.data_loader.conll_dataset import NERDataset, Vocab, make_collate, normalize_text
from .model import BiLSTMCRF


class BiLSTMCRFPredictor:
    """Class hỗ trợ nạp checkpoint và suy luận cho câu văn bản mới."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        segmenter: Callable[[str], List[str]] | None = None,
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.cfg = ckpt["cfg"]

        self.word_vocab = Vocab.from_itos(ckpt["word_vocab"])
        self.char_vocab = Vocab.from_itos(ckpt["char_vocab"])
        self.tag_to_id = ckpt["tag_to_id"]
        raw_id2tag = ckpt.get("id_to_tag", {v: k for k, v in self.tag_to_id.items()})
        self.id_to_tag = {int(k): v for k, v in raw_id2tag.items()}

        m_cfg = self.cfg.get("model", {})
        e_cfg = self.cfg.get("embedding", {})
        d_cfg = self.cfg.get("data", {})

        self.model = BiLSTMCRF(
            vocab_size=len(self.word_vocab),
            num_tags=len(self.tag_to_id),
            n_chars=len(self.char_vocab),
            word_dim=e_cfg.get("dim", 300),
            emb_matrix=None,
            freeze_emb=False,
            char_dim=m_cfg.get("char_dim", 30),
            char_filters=m_cfg.get("char_filters", 50),
            use_char=m_cfg.get("use_char", True),
            char_encoder_type=m_cfg.get("char_encoder_type", "cnn"),
            char_dropout=m_cfg.get("char_dropout", 0.5),
            hidden=m_cfg.get("hidden", 256),
            num_layers=m_cfg.get("num_layers", 2),
            dropout=0.0,
            word_dropout=0.0,
            use_crf=m_cfg.get("use_crf", True),
            constrain_bio=m_cfg.get("constrain_bio", False),
            id_to_tag=self.id_to_tag,
        ).to(self.device)

        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        if segmenter is None:
            # Mặc định dùng PyVi word tokenizer nếu có
            try:
                from pyvi import ViTokenizer

                self.segmenter = lambda text: ViTokenizer.tokenize(text).split()
            except ImportError:
                self.segmenter = lambda text: text.split()
        else:
            self.segmenter = segmenter

        self.lower = d_cfg.get("lower_words", True)
        self.max_word_len = d_cfg.get("max_word_len", 40)
        self.collate_fn = make_collate()

    def predict(self, text: str) -> List[Tuple[str, str]]:
        """Nhận vào 1 câu thô, chuẩn hóa, tách từ và dự đoán nhãn NER BIO."""
        text = normalize_text(text)
        tokens = self.segmenter(text)
        if not tokens:
            return []

        dummy_tags = ["O"] * len(tokens)
        ds = NERDataset(
            [(tokens, dummy_tags)],
            self.word_vocab,
            self.char_vocab,
            self.tag_to_id,
            lower_words=self.lower,
            max_word_len=self.max_word_len,
        )
        batch = self.collate_fn([ds[0]])
        batch = {k: v.to(self.device) for k, v in batch.items()}

        preds = self.model.predict(batch)[0]
        return [(tok, self.id_to_tag[pred_id]) for tok, pred_id in zip(tokens, preds)]

    def predict_entities(self, text: str) -> List[Dict[str, Any]]:
        """Dự đoán và gộp các token thành danh sách thực thể span hoàn chỉnh."""
        token_tags = self.predict(text)
        if not token_tags:
            return []

        tokens = [tok for tok, _ in token_tags]
        tags = [tag for _, tag in token_tags]
        ents = Entities([tags], scheme=IOB2, suffix=False).entities[0]
        return [
            {
                "text": " ".join(tokens[e.start : e.end]),
                "label": e.tag,
                "start": e.start,
                "end": e.end,
            }
            for e in ents
        ]

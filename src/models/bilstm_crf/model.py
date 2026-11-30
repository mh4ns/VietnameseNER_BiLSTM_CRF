from __future__ import annotations

from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .char_encoder import CharBiLSTM, CharCNN
from .crf import CRF


class BiLSTMCRF(nn.Module):
    """
    Kiến trúc mạng BiLSTM-CRF kết hợp Word Embedding và Char Embedding cho NER:
    Input tokens -> Word Embedding (300d)  ┐
                 -> Char Encoder (50d)     ├─ concat -> Dropout -> BiLSTM (2x256) -> Linear -> CRF
    """

    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        n_chars: int = 0,
        word_dim: int = 300,
        emb_matrix: np.ndarray | None = None,
        freeze_emb: bool = False,
        char_dim: int = 30,
        char_filters: int = 50,
        use_char: bool = True,
        char_encoder_type: str = "cnn",  # "cnn" hoặc "bilstm"
        char_dropout: float = 0.5,
        hidden: int = 256,
        num_layers: int = 2,
        dropout: float = 0.33,
        word_dropout: float = 0.05,
        use_crf: bool = True,
        constrain_bio: bool = False,
        id_to_tag: Dict[int, str] | None = None,
        pad_idx: int = 0,
        unk_idx: int = 1,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.unk_idx = unk_idx
        self.word_dropout = word_dropout
        self.use_char = use_char and n_chars > 0
        self.use_crf = use_crf

        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=pad_idx)
        if emb_matrix is not None:
            self.word_emb.weight.data.copy_(torch.from_numpy(emb_matrix))
        self.word_emb.weight.requires_grad = not freeze_emb

        in_dim = word_dim
        if self.use_char:
            if char_encoder_type == "bilstm":
                self.char_enc = CharBiLSTM(
                    n_chars,
                    char_dim=char_dim,
                    hidden_dim=char_filters // 2,
                    dropout=char_dropout,
                    pad_idx=pad_idx,
                )
            else:
                self.char_enc = CharCNN(
                    n_chars,
                    char_dim=char_dim,
                    num_filters=char_filters,
                    dropout=char_dropout,
                    pad_idx=pad_idx,
                )
            in_dim += self.char_enc.out_dim

        self.drop_in = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            in_dim,
            hidden,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop_out = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_tags)
        self.crf = (
            CRF(num_tags, id_to_tag=id_to_tag, constrain_bio=constrain_bio)
            if use_crf
            else None
        )

    def _emissions(
        self,
        words: torch.Tensor,
        chars: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        # Word dropout: thay ngẫu nhiên một số từ bằng UNK khi train để chống dựa dẫm word id
        if self.training and self.word_dropout > 0:
            drop = (torch.rand_like(words, dtype=torch.float) < self.word_dropout) & (words != self.pad_idx)
            words = words.masked_fill(drop, self.unk_idx)

        x = self.word_emb(words)
        if self.use_char:
            x = torch.cat([x, self.char_enc(chars)], dim=-1)
        x = self.drop_in(x)

        T = x.size(1)
        # lengths luôn phải ở CPU dạng int64
        cpu_lengths = lengths.cpu().clamp(min=1)
        packed = pack_padded_sequence(x, cpu_lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.fc(self.drop_out(out))  # [B, T, num_tags]

    def loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        emissions = self._emissions(batch["words"], batch["chars"], batch["lengths"])
        if self.use_crf:
            return self.crf(emissions, batch["tags"], batch["mask"], reduction="mean")
        mask = batch["mask"]
        if not mask.any():
            return emissions.sum() * 0.0
        return F.cross_entropy(emissions[mask], batch["tags"][mask], reduction="mean")

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> List[List[int]]:
        was_training = self.training
        self.eval()
        try:
            emissions = self._emissions(batch["words"], batch["chars"], batch["lengths"])
            if self.use_crf:
                return self.crf.decode(emissions, batch["mask"])
            pred_ids = emissions.argmax(dim=-1)
            lengths = batch["lengths"].tolist()
            return [pred_ids[b, : int(n)].tolist() for b, n in enumerate(lengths)]
        finally:
            self.train(was_training)

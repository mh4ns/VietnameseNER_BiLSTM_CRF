from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


def build_bio_constraints(
    id_to_tag: Dict[int, str],
    penalty: float = -1e4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tạo ma trận ràng buộc BIO hợp lệ cho start và transitions.
    - Không cho phép bắt đầu câu bằng nhãn I-*.
    - Không cho phép chuyển sang I-X nếu nhãn trước là O hoặc khác thực thể X.
    """
    norm_map = {int(k): v for k, v in id_to_tag.items()}
    K = len(norm_map)
    if K == 0 or set(norm_map.keys()) != set(range(K)):
        raise ValueError(f"id_to_tag keys must be 0..{K - 1}, got {sorted(norm_map.keys())}")

    start_constraints = torch.zeros(K, dtype=torch.float32)
    trans_constraints = torch.zeros(K, K, dtype=torch.float32)

    for j in range(K):
        tag_j = norm_map[j]
        if tag_j.startswith("I-"):
            start_constraints[j] = penalty
            for i in range(K):
                tag_i = norm_map[i]
                if tag_i == "O" or not tag_i.startswith(("B-", "I-")) or tag_i[2:] != tag_j[2:]:
                    trans_constraints[i, j] = penalty

    return start_constraints, trans_constraints


class CRF(nn.Module):
    """
    Linear-chain CRF (Conditional Random Field), batch_first.
    emissions: [B, T, K] float (điểm thế vị trí từ LSTM / Linear)
    tags: [B, T] long (chuỗi nhãn đúng)
    mask: [B, T] bool (True cho token thật, False cho padding)

    transitions[i, j] = điểm chuyển từ nhãn i sang nhãn j.
    """

    def __init__(
        self,
        num_tags: int,
        id_to_tag: Dict[int, str] | None = None,
        constrain_bio: bool = False,
        constraint_penalty: float = -1e4,
    ):
        super().__init__()
        if constrain_bio and id_to_tag is None:
            raise ValueError("id_to_tag is required when constrain_bio=True")
        if id_to_tag is not None and len(id_to_tag) != num_tags:
            raise ValueError(f"len(id_to_tag) ({len(id_to_tag)}) != num_tags ({num_tags})")

        self.num_tags = num_tags
        self.constrain_bio = constrain_bio
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        for p in (self.start_transitions, self.end_transitions, self.transitions):
            nn.init.uniform_(p, -0.1, 0.1)

        if constrain_bio:
            assert id_to_tag is not None
            start_c, trans_c = build_bio_constraints(id_to_tag, penalty=constraint_penalty)
        else:
            start_c = torch.zeros(num_tags, dtype=torch.float32)
            trans_c = torch.zeros(num_tags, num_tags, dtype=torch.float32)
        self.register_buffer("start_constraints", start_c)
        self.register_buffer("trans_constraints", trans_c)

    def _eff_start(self) -> torch.Tensor:
        return self.start_transitions + self.start_constraints

    def _eff_trans(self) -> torch.Tensor:
        return self.transitions + self.trans_constraints

    def _score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Tính điểm s(X, y*) của chuỗi nhãn mục tiêu."""
        B, T, _ = emissions.shape
        mf = mask.float()
        eff_start = self._eff_start()
        eff_trans = self._eff_trans()

        score = eff_start[tags[:, 0]]
        score = score + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)

        for t in range(1, T):
            trans = eff_trans[tags[:, t - 1], tags[:, t]]
            emit = emissions[:, t].gather(1, tags[:, t : t + 1]).squeeze(1)
            score = score + (trans + emit) * mf[:, t]

        last_idx = (mask.long().sum(1) - 1).clamp(min=0)  # vị trí token cuối thật
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return score + self.end_transitions[last_tags]

    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Tính log Z(X) bằng thuật toán Forward (Quy hoạch động trong Log-space)."""
        B, T, K = emissions.shape
        eff_start = self._eff_start()
        eff_trans = self._eff_trans()

        alpha = eff_start.unsqueeze(0) + emissions[:, 0]  # [B, K]

        for t in range(1, T):
            # [B, K, 1] + [1, K, K] + [B, 1, K] -> [B, K, K]
            # logsumexp theo chiều nhãn xuất phát (dim=1)
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + eff_trans.unsqueeze(0) + emissions[:, t].unsqueeze(1),
                dim=1,
            )
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)  # padding: giữ nguyên

        return torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Negative Log-Likelihood (NLL) Loss: log Z(X) - s(X, y*). NLL >= 0."""
        nll = self._log_partition(emissions, mask) - self._score(emissions, tags, mask)
        if reduction == "mean":
            return nll.mean()
        if reduction == "sum":
            return nll.sum()
        return nll

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        """Thuật toán Viterbi giải mã chuỗi nhãn tối ưu. Trả về List[List[int]]."""
        B, T, K = emissions.shape
        eff_start = self._eff_start()
        eff_trans = self._eff_trans()

        score = eff_start.unsqueeze(0) + emissions[:, 0]  # [B, K]
        history = []

        for t in range(1, T):
            cand = score.unsqueeze(2) + eff_trans.unsqueeze(0)  # [B, K(from), K(to)]
            best, best_prev = cand.max(dim=1)  # [B, K(to)]
            nxt = best + emissions[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            history.append(best_prev)

        score = score + self.end_transitions.unsqueeze(0)
        best_last = score.argmax(dim=1)
        lengths = mask.long().sum(1)
        paths: List[List[int]] = []

        for b in range(B):
            n = int(lengths[b])
            if n == 0:
                paths.append([])
                continue
            tag = int(best_last[b])
            path = [tag]
            for t in range(n - 1, 0, -1):
                tag = int(history[t - 1][b, tag])
                path.append(tag)
            paths.append(path[::-1])

        return paths

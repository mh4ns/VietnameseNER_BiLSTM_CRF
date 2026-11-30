import itertools
import pytest
import torch
from src.models.bilstm_crf.crf import CRF, build_bio_constraints


ID_TO_TAG = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-LOC", 4: "I-LOC"}


def brute_force(crf: CRF, em: torch.Tensor, mask_len: int):
    """
    em: [T, K] của 1 câu.
    Tính log Z và đường đi tối ưu bằng cách vét cạn K^T khả năng (dùng _eff_start/_eff_trans).
    """
    T, K = mask_len, em.shape[1]
    eff_start = crf._eff_start()
    eff_trans = crf._eff_trans()
    scores, paths = [], []
    for y in itertools.product(range(K), repeat=T):
        s = eff_start[y[0]] + em[0, y[0]]
        for t in range(1, T):
            s = s + eff_trans[y[t - 1], y[t]] + em[t, y[t]]
        s = s + crf.end_transitions[y[-1]]
        scores.append(s)
        paths.append(list(y))
    scores_tensor = torch.stack(scores)
    best_idx = int(scores_tensor.argmax())
    return torch.logsumexp(scores_tensor, dim=0), paths[best_idx]


def _has_illegal_bio(path: list[int], id_to_tag: dict[int, str]) -> bool:
    for t, tag_id in enumerate(path):
        tag = id_to_tag[tag_id]
        if tag.startswith("I-"):
            if t == 0:
                return True
            prev = id_to_tag[path[t - 1]]
            if prev == "O" or prev[2:] != tag[2:]:
                return True
    return False


def test_crf_matches_bruteforce():
    torch.manual_seed(42)
    K, T = 4, 5
    crf = CRF(K)
    em = torch.randn(2, T, K)
    # Câu 1 dài 5, Câu 2 dài 3 (có padding ở 2 vị trí cuối)
    mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]],
        dtype=torch.bool,
    )
    tags = torch.randint(0, K, (2, T))

    logz = crf._log_partition(em, mask)
    paths = crf.decode(em, mask)

    for b, n in enumerate([5, 3]):
        ref_logz, ref_path = brute_force(crf, em[b], n)
        assert torch.allclose(logz[b], ref_logz, atol=1e-4)
        assert paths[b] == ref_path

    # NLL phải luôn >= 0
    nll = crf(em, tags, mask, reduction="none")
    assert (nll >= -1e-5).all()


def test_bio_constrained_crf_matches_bruteforce():
    torch.manual_seed(99)
    K, T = len(ID_TO_TAG), 4
    crf = CRF(K, id_to_tag=ID_TO_TAG, constrain_bio=True, constraint_penalty=-1e4)
    em = torch.randn(2, T, K)
    mask = torch.tensor(
        [[True, True, True, True], [True, True, False, False]],
        dtype=torch.bool,
    )
    tags = torch.tensor([[1, 2, 0, 3], [0, 3, 0, 0]], dtype=torch.long)

    logz = crf._log_partition(em, mask)
    paths = crf.decode(em, mask)

    for b, n in enumerate([4, 2]):
        ref_logz, ref_path = brute_force(crf, em[b], n)
        assert torch.allclose(logz[b], ref_logz, atol=1e-4)
        assert paths[b] == ref_path
        assert not _has_illegal_bio(paths[b], ID_TO_TAG)

    nll = crf(em, tags, mask, reduction="none")
    assert (nll >= -1e-5).all()


@pytest.mark.parametrize("constrain_bio", [False, True])
def test_crf_single_token_sentence(constrain_bio: bool):
    torch.manual_seed(7)
    K = len(ID_TO_TAG)
    crf = CRF(K, id_to_tag=ID_TO_TAG, constrain_bio=constrain_bio)
    em = torch.tensor([[[0.5, 1.0, 50.0, 0.2, 40.0]]], dtype=torch.float32)
    mask = torch.tensor([[True]], dtype=torch.bool)
    tags = torch.tensor([[1]], dtype=torch.long)

    logz = crf._log_partition(em, mask)
    ref_logz, ref_path = brute_force(crf, em[0], 1)
    paths = crf.decode(em, mask)

    assert torch.allclose(logz[0], ref_logz, atol=1e-4)
    assert paths[0] == ref_path
    if constrain_bio:
        assert not _has_illegal_bio(paths[0], ID_TO_TAG)
    assert crf(em, tags, mask).item() >= -1e-5


def test_bio_constraints_block_illegal_transitions_under_strong_emissions():
    K = len(ID_TO_TAG)
    crf = CRF(K, id_to_tag=ID_TO_TAG, constrain_bio=True, constraint_penalty=-1e4)

    # Emissions strongly favor illegal transitions:
    # t=0: I-PER (2), t=1: O (0), t=2: I-LOC (4), t=3: B-PER (1), t=4: I-LOC (4)
    em = torch.zeros(1, 5, K)
    em[0, 0, 2] = 50.0   # START -> I-PER (illegal)
    em[0, 1, 0] = 50.0   # O
    em[0, 2, 4] = 50.0   # O -> I-LOC (illegal)
    em[0, 3, 1] = 50.0   # B-PER
    em[0, 4, 4] = 50.0   # B-PER -> I-LOC (illegal)
    mask = torch.ones(1, 5, dtype=torch.bool)

    paths = crf.decode(em, mask)
    assert not _has_illegal_bio(paths[0], ID_TO_TAG)


def test_crf_init_and_constraints_validation():
    start_c, trans_c = build_bio_constraints({str(k): v for k, v in ID_TO_TAG.items()}, penalty=-1e4)
    assert start_c.shape == (5,)
    assert trans_c.shape == (5, 5)
    assert start_c[2] == -1e4 and start_c[4] == -1e4
    assert start_c[0] == 0.0 and start_c[1] == 0.0
    assert trans_c[1, 2] == 0.0  # B-PER -> I-PER allowed
    assert trans_c[2, 2] == 0.0  # I-PER -> I-PER allowed
    assert trans_c[0, 2] == -1e4  # O -> I-PER blocked
    assert trans_c[1, 4] == -1e4  # B-PER -> I-LOC blocked

    with pytest.raises(ValueError):
        CRF(5, id_to_tag=None, constrain_bio=True)
    with pytest.raises(ValueError):
        CRF(4, id_to_tag=ID_TO_TAG, constrain_bio=True)
    with pytest.raises(ValueError):
        build_bio_constraints({0: "O", 2: "B-PER"})

    crf = CRF(5, id_to_tag=ID_TO_TAG, constrain_bio=True)
    param_names = {n for n, _ in crf.named_parameters()}
    assert "start_constraints" not in param_names
    assert "trans_constraints" not in param_names


def test_crf_loss_decreases_on_optimization():
    torch.manual_seed(42)
    K, T = 5, 6
    crf = CRF(K)
    em = torch.randn(4, T, K, requires_grad=True)
    mask = torch.ones(4, T, dtype=torch.bool)
    tags = torch.randint(0, K, (4, T))

    optimizer = torch.optim.Adam(list(crf.parameters()) + [em], lr=0.05)
    initial_loss = crf(em, tags, mask).item()

    for _ in range(50):
        optimizer.zero_grad()
        loss = crf(em, tags, mask)
        loss.backward()
        optimizer.step()

    final_loss = crf(em, tags, mask).item()
    assert final_loss < initial_loss * 0.1, f"Loss should drop significantly: {initial_loss:.4f} -> {final_loss:.4f}"

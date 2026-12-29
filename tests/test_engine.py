"""The array engine must give exactly the alignments of the plain, cell-by-cell method of the paper."""

import numpy as np
import pytest
import torch

from babappalign import engine


def reference_gotoh(scores, gap_open, gap_extend):
    """The dynamic programming of versions 1.x, one cell at a time."""
    m, n = scores.shape
    neg = -1e12
    M, Ix, Iy = (np.full((m + 1, n + 1), neg) for _ in range(3))
    tm, tx, ty = (np.zeros((m + 1, n + 1), dtype=int) for _ in range(3))
    M[0, 0] = 0.0
    for i in range(1, m + 1):
        Ix[i, 0], tx[i, 0] = gap_open + (i - 1) * gap_extend, 1
    for j in range(1, n + 1):
        Iy[0, j], ty[0, j] = gap_open + (j - 1) * gap_extend, 2
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            prev = [M[i - 1, j - 1], Ix[i - 1, j - 1], Iy[i - 1, j - 1]]
            k = int(np.argmax(prev))
            M[i, j], tm[i, j] = prev[k] + scores[i - 1, j - 1], k
            a, b = M[i - 1, j] + gap_open, Ix[i - 1, j] + gap_extend
            Ix[i, j], tx[i, j] = (a, 0) if a >= b else (b, 1)
            a, b = M[i, j - 1] + gap_open, Iy[i, j - 1] + gap_extend
            Iy[i, j], ty[i, j] = (a, 0) if a >= b else (b, 2)
    state, i, j, path = int(np.argmax([M[m, n], Ix[m, n], Iy[m, n]])), m, n, []
    while i or j:
        path.append(state)
        if state == 0:
            state, i, j = tm[i, j], i - 1, j - 1
        elif state == 1:
            state, i = tx[i, j], i - 1
        else:
            state, j = ty[i, j], j - 1
    return np.array(path[::-1])


def reference_alignment(embeddings, score, gap_open, gap_extend, order):
    """Progressive alignment with explicit loops over columns and members."""
    members = [order[0]]
    rows = [list(range(len(embeddings[order[0]])))]
    for new in order[1:]:
        means, weight = [], []
        for c in range(len(rows[0])):
            here = [embeddings[k][r[c]] for k, r in zip(members, rows) if r[c] is not None]
            means.append(torch.stack(here).mean(dim=0))
            weight.append(max(len(here) / len(rows), 0.3))
        scores = score(torch.stack(means), embeddings[new]) * np.array(weight)[:, None]
        path, grown, added, i, j = reference_gotoh(scores, gap_open, gap_extend), [[] for _ in rows], [], 0, 0
        for state in path:
            for r, g in zip(rows, grown):
                g.append(r[i] if state != 2 else None)
            added.append(j if state != 1 else None)
            i += state != 2
            j += state != 1
        rows, members = grown + [added], members + [new]
    out = [None] * len(rows)
    for k, r in zip(members, rows):
        out[k] = [-1 if x is None else x for x in r]
    return np.array(out)


def family(seed, dim=24):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(int(torch.randint(4, 40, (1,), generator=g)), dim, generator=g)
    out = []
    for _ in range(int(torch.randint(2, 8, (1,), generator=g))):
        keep = torch.rand(len(base), generator=g) > 0.15
        keep[0] = True
        out.append(base[keep] + 0.3 * torch.randn(int(keep.sum()), dim, generator=g))
    return out


def score(a, b):
    return (torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(b, dim=1).T * 6 - 1.5).numpy().astype(float)


@pytest.mark.parametrize("gaps", [(-2.5, -0.7), (-7.5, -2.1), (-1.5, -0.3)])
@pytest.mark.parametrize("order", ["upgma", "input", "random"])
def test_same_alignment_as_the_plain_method(gaps, order):
    for seed in range(12):
        embeddings = family(seed)
        joined = engine.alignment_order(embeddings, order, seed=3)
        expected = reference_alignment(embeddings, score, *gaps, joined)
        got = engine.progressive_alignment(embeddings, score, *gaps, order=order, seed=3)
        assert np.array_equal(got, expected)


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (17, 23)])
def test_dynamic_programming_on_odd_shapes(shape):
    scores = np.random.default_rng(0).normal(size=shape)
    assert np.array_equal(engine.gotoh(scores, -2.5, -0.7), reference_gotoh(scores, -2.5, -0.7))


@pytest.mark.parametrize("refine", [False, True])
def test_every_residue_is_kept_in_order(refine):
    for seed in range(8):
        embeddings = family(seed)
        columns = engine.progressive_alignment(embeddings, score, refine=refine)
        for row, embedding in zip(columns, embeddings):
            assert row[row >= 0].tolist() == list(range(len(embedding)))
        assert (columns >= 0).any(axis=0).all()

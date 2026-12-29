"""The alignment engine: progressive profile-sequence alignment with exact affine-gap dynamic programming.

This is the algorithm of the Bioinformatics (2026) paper, written with array operations. The recursion, the
tie-breaking and the arithmetic are unchanged, so it gives the same alignments; tests/test_engine.py checks it
against a cell-by-cell reference implementation.
"""

from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch

GAP_OPEN = -2.5
GAP_EXTEND = -0.7
ORDERS = ("upgma", "input", "random")
CONFIDENCE_FLOOR = 0.3  # lowest occupancy weight of a profile column
NEG_INF = -1e12

M, X, Y = 0, 1, 2  # match, gap in the sequence, gap in the profile


def alignment_order(embeddings: Sequence[torch.Tensor], order: str = "upgma", seed: int = 0) -> List[int]:
    """The order in which sequences join the profile. 'upgma' clusters the mean embeddings by cosine distance."""
    n = len(embeddings)
    indices = list(range(n))
    if order == "input":
        return indices
    if order == "random":
        random.Random(seed).shuffle(indices)
        return indices
    if order != "upgma":
        raise ValueError(f"Unknown order '{order}'. Use one of: {', '.join(ORDERS)}.")
    if n <= 2:
        return indices

    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist

    centroids = np.asarray([e.mean(dim=0).detach().cpu().numpy() for e in embeddings], dtype=float)
    distances = np.nan_to_num(pdist(centroids, metric="cosine"), nan=1.0, posinf=1.0, neginf=1.0)
    if np.allclose(distances, 0.0):
        return indices
    return leaves_list(linkage(distances, method="average")).tolist()


def column_means(residues: torch.Tensor, columns: np.ndarray, offsets: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
    """Mean embedding and occupancy of every profile column.

    ``residues`` holds all embeddings end to end, ``columns`` the residue index of each member in each column
    (-1 for a gap) and ``offsets`` where each member starts in ``residues``.
    """
    present = columns >= 0
    counts = present.sum(axis=0)
    flat = columns + offsets[:, None]
    means = residues.new_empty((columns.shape[1], residues.shape[1]))
    for k in np.unique(counts):
        cols = np.flatnonzero(counts == k)
        rows = flat[:, cols].T[present[:, cols].T].reshape(len(cols), k).T  # k members x columns, in member order
        pick = torch.from_numpy(rows.copy().reshape(-1)).to(residues.device)
        mean = residues.index_select(0, pick).reshape(int(k), len(cols), -1).mean(dim=0)
        means[torch.from_numpy(cols).to(residues.device)] = mean
    return means, np.maximum(counts / columns.shape[0], CONFIDENCE_FLOOR)


def gotoh(scores: np.ndarray, gap_open: float, gap_extend: float) -> np.ndarray:
    """Best global alignment for a score matrix, as an array of states (M, X or Y) from start to end."""
    m, n = scores.shape
    extend = gap_extend * np.arange(n + 1)
    best_m = np.full(n + 1, NEG_INF)
    best_x = np.full(n + 1, NEG_INF)
    best_y = np.full(n + 1, NEG_INF)
    best_m[0] = 0.0
    if n:
        best_y[1:] = gap_open + np.arange(n) * gap_extend
    from_m = np.zeros((m + 1, n + 1), dtype=np.int8)
    from_x = np.zeros((m + 1, n + 1), dtype=np.int8)
    from_y = np.zeros((m + 1, n + 1), dtype=np.int8)
    from_x[1:, 0] = X
    from_y[0, 1:] = Y

    for i in range(1, m + 1):
        new_m = np.full(n + 1, NEG_INF)
        previous = np.stack((best_m[:-1], best_x[:-1], best_y[:-1]))
        state = previous.argmax(axis=0)
        new_m[1:] = previous[state, np.arange(n)] + scores[i - 1]
        from_m[i, 1:] = state

        opened, extended = best_m + gap_open, best_x + gap_extend
        new_x = np.where(opened >= extended, opened, extended)
        from_x[i, 1:] = np.where(opened >= extended, M, X)[1:]
        new_x[0] = gap_open + (i - 1) * gap_extend

        # A gap in the profile depends on its left neighbour. Unrolled, it is a running maximum.
        new_y = np.full(n + 1, NEG_INF)
        start = new_m[:-1] + gap_open
        new_y[1:] = np.maximum.accumulate(start - extend[:-1]) + extend[:-1]
        from_y[i, 1:] = np.where(start >= new_y[:-1] + gap_extend, M, Y)
        best_m, best_x, best_y = new_m, new_x, new_y

    path = []
    state = int(np.argmax([best_m[n], best_x[n], best_y[n]]))
    i, j = m, n
    while i > 0 or j > 0:
        path.append(state)
        if state == M:
            state, i, j = int(from_m[i, j]), i - 1, j - 1
        elif state == X:
            state, i = int(from_x[i, j]), i - 1
        else:
            state, j = int(from_y[i, j]), j - 1
    return np.array(path[::-1], dtype=np.int8)


def add_sequence(columns: np.ndarray, length: int, path: np.ndarray) -> np.ndarray:
    """Profile columns after joining a sequence of ``length`` residues along ``path``."""
    in_profile, in_sequence = path != Y, path != X
    out = np.full((columns.shape[0] + 1, len(path)), -1, dtype=np.int64)
    out[:-1, in_profile] = columns
    out[-1, in_sequence] = np.arange(length)
    return out


def progressive_alignment(
    embeddings: Sequence[torch.Tensor],
    score: Callable[[torch.Tensor, torch.Tensor], np.ndarray],
    gap_open: float = GAP_OPEN,
    gap_extend: float = GAP_EXTEND,
    order: str = "upgma",
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
    refine: bool = False,
) -> np.ndarray:
    """Align sequences given their residue embeddings and a residue scorer.

    With ``refine``, every sequence is then taken out once and aligned again to the rest. The published method does
    not do this. Returns one row per input sequence, in input order, with the residue index in each column or -1 for a gap.
    """
    joined = alignment_order(embeddings, order, seed)
    lengths = [int(embeddings[k].shape[0]) for k in joined]
    residues = torch.cat([embeddings[k] for k in joined])
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    n = len(joined)
    refine = refine and n > 2
    steps = 2 * n - 1 if refine else n - 1

    def join(profile: np.ndarray, members: np.ndarray, k: int) -> np.ndarray:
        """Align sequence k to a profile of ``members`` and add it as the last row."""
        means, occupancy = column_means(residues, profile, offsets[members])
        scores = score(means, residues[offsets[k]:offsets[k] + lengths[k]]) * occupancy[:, None]
        return add_sequence(profile, lengths[k], gotoh(scores, gap_open, gap_extend))

    columns = np.arange(lengths[0], dtype=np.int64)[None, :]
    for k in range(1, n):
        columns = join(columns, np.arange(k), k)
        if progress:
            progress(k, steps)
    for k in range(n if refine else 0):
        others = np.delete(np.arange(n), k)
        rest = columns[others]
        rest = join(rest[:, (rest >= 0).any(axis=0)], others, k)
        columns = np.insert(rest[:-1], k, rest[-1], axis=0)
        if progress:
            progress(n + k, steps)
    out = np.empty_like(columns)
    out[joined] = columns
    return out


def write_rows(columns: np.ndarray, seqs: Sequence[str]) -> List[str]:
    """Turn residue indices into gapped sequences."""
    rows = []
    for row, seq in zip(columns, seqs):
        letters = np.frombuffer((seq + "-").encode("ascii"), dtype=np.uint8)
        rows.append(letters[row].tobytes().decode("ascii"))  # index -1 picks the final '-'
    return rows

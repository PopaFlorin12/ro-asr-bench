"""Word/character error rates, alignment and confidence intervals."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Edit = tuple[str, str]  # (reference word, hypothesis word); "" marks an insertion or a deletion


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(diagonal + (r != h), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[Edit]:
    """The edits (no matches) of one minimal alignment, in order."""
    cost = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    cost[:, 0], cost[0, :] = range(len(ref) + 1), range(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    edits, i, j = [], len(ref), len(hyp)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            if ref[i] != hyp[j]:
                edits.append((ref[i], hyp[j]))
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
            edits.append((ref[i], ""))
        else:
            j -= 1
            edits.append(("", hyp[j]))
    return edits[::-1]


def bootstrap_ci(
    errors: Sequence[int], lengths: Sequence[int], groups: Sequence[str], baseline: Sequence[int] | None = None,
    samples: int = 2000, seed: int = 0,
) -> tuple[float, float]:
    """95% interval of the corpus error rate, or of its difference to a paired `baseline`.

    Whole groups are resampled: FLEURS has several speakers reading the same sentence, so
    utterances are not independent and a plain bootstrap would be overconfident.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    delta = np.asarray(errors) - (0 if baseline is None else np.asarray(baseline))
    group_errors = np.bincount(index, weights=delta)
    group_lengths = np.bincount(index, weights=lengths)
    picks = np.random.default_rng(seed).integers(0, len(group_errors), (samples, len(group_errors)))
    rates = group_errors[picks].sum(1) / group_lengths[picks].sum(1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)

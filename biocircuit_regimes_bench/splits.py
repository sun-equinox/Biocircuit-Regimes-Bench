"""Standard SciML dataset splits: stratified In-Distribution (ID) and OOD-Parameter extrapolation."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from .circuits import CIRCUIT_SPECS


def assign_splits(
    circuit_id: str,
    params_list: Sequence[Sequence[float]],
    labels: Sequence[str],
    seed: int = 42,
    ood_top_fraction: float = 0.15,
) -> Tuple[List[str], List[str]]:
    """Assign both `split_id` (stratified 80/10/10) and `split_ood` (upper-tail extrapolation).

    Returns
    -------
    split_id : List[str]
        Values in {"train", "val", "test"} stratified by `regime_label`.
    split_ood : List[str]
        Values in {"ood_train", "ood_val", "ood_test"} where `ood_test` holds out the
        top `ood_top_fraction` of `CIRCUIT_SPECS[circuit_id].ood_param`.
    """
    n = len(labels)
    spec = CIRCUIT_SPECS[circuit_id]
    rng = random.Random(seed + sum(ord(c) for c in circuit_id))

    # 1. Stratified In-Distribution split (80 / 10 / 10)
    by_label: Dict[str, List[int]] = {}
    for idx, lab in enumerate(labels):
        by_label.setdefault(lab, []).append(idx)

    split_id = ["train"] * n
    for lab, indices in sorted(by_label.items()):
        shuffled = list(indices)
        rng.shuffle(shuffled)
        m = len(shuffled)
        n_test = max(1, int(round(0.10 * m))) if m >= 5 else 0
        n_val = max(1, int(round(0.10 * m))) if m >= 10 else 0
        for idx in shuffled[:n_test]:
            split_id[idx] = "test"
        for idx in shuffled[n_test : n_test + n_val]:
            split_id[idx] = "val"

    # 2. OOD-Parameter extrapolation split (upper tail of `ood_param`)
    ood_col = next(i for i, p in enumerate(spec.params) if p.name == spec.ood_param)
    ood_vals = sorted(p[ood_col] for p in params_list)
    cutoff_idx = max(0, min(n - 1, int(round((1.0 - ood_top_fraction) * n))))
    threshold = ood_vals[cutoff_idx] if ood_vals else 0.0

    split_ood = ["ood_train"] * n
    in_domain_indices: List[int] = []
    for idx, p in enumerate(params_list):
        if p[ood_col] >= threshold:
            split_ood[idx] = "ood_test"
        else:
            in_domain_indices.append(idx)

    rng.shuffle(in_domain_indices)
    n_ood_val = int(round(0.12 * len(in_domain_indices)))
    for idx in in_domain_indices[:n_ood_val]:
        split_ood[idx] = "ood_val"

    return split_id, split_ood

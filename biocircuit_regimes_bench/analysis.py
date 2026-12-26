"""Matched-domain host-burden erosion analysis (zero box-mismatch confounders).

Slices `burden_toggle` and `burden_repressilator` internally by `(kappa_b, c_r)` strata
so functional regime shrinkage (R-index erosion) and `burden_collapse` onset are measured
within the exact same parameter box and ODE structure.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .classifier import compute_empirical_r_index

DEFAULT_KAPPA_BINS: Tuple[Tuple[str, float, float], ...] = (
    ("low_load (<0.005)", 0.0, 0.005),
    ("mild_load (0.005-0.02)", 0.005, 0.02),
    ("moderate_load (0.02-0.1)", 0.02, 0.10),
    ("high_load (>=0.1)", 0.10, float("inf")),
)


def _extract_columns(
    table: Any,
) -> Tuple[List[float], List[float], List[str]]:
    """Accept either a pandas.DataFrame or a sequence of row dicts."""
    if hasattr(table, "to_dict") and hasattr(table, "__getitem__"):
        kappa_b = [float(x) for x in table["kappa_b"].tolist()]
        c_r = [float(x) for x in table["c_r"].tolist()]
        labels = [str(x) for x in table["regime_label"].tolist()]
        return kappa_b, c_r, labels
    rows: Iterable[Mapping[str, Any]] = table
    kappa_b, c_r, labels = [], [], []
    for row in rows:
        kappa_b.append(float(row["kappa_b"]))
        c_r.append(float(row["c_r"]))
        labels.append(str(row["regime_label"]))
    return kappa_b, c_r, labels


def compute_matched_domain_burden_erosion(
    table: Any,
    target_regime: str,
    kappa_bins: Sequence[Tuple[str, float, float]] = DEFAULT_KAPPA_BINS,
    near_zero_thresh: float = 0.005,
) -> Dict[str, Any]:
    """Quantify matched-domain host-burden erosion within a single burden-coupled dataset.

    Parameters
    ----------
    table : pandas.DataFrame or Sequence[Mapping]
        Must contain columns/keys `kappa_b`, `c_r`, and `regime_label`.
    target_regime : str
        Primary functional regime (`"bistable"` for `burden_toggle`,
        `"sustained_oscillation"` for `burden_repressilator`).
    kappa_bins : Sequence[(label, lo, hi)]
        Half-open `[lo, hi)` bins on protein growth-burden coupling `kappa_b`.
    near_zero_thresh : float
        Upper bound on both `kappa_b` and `c_r` defining the near-zero-burden reference slice.
    """
    kappa_b, c_r, labels = _extract_columns(table)
    n_total = len(labels)
    if n_total == 0:
        raise ValueError("Input table is empty.")

    # Reference slice: near-zero load (both kappa_b and c_r < near_zero_thresh)
    ref_labels = [
        lab for kb, cr, lab in zip(kappa_b, c_r, labels) if kb < near_zero_thresh and cr < near_zero_thresh
    ]
    ref_r = compute_empirical_r_index(ref_labels) if ref_labels else {}
    ref_target = ref_r.get(target_regime, 0.0)

    # Full-dataset overall fraction
    overall_r = compute_empirical_r_index(labels)
    overall_target = overall_r.get(target_regime, 0.0)

    # Stratified by kappa_b bins
    strata: List[Dict[str, Any]] = []
    for bin_name, lo, hi in kappa_bins:
        sub_labels = [lab for kb, lab in zip(kappa_b, labels) if lo <= kb < hi]
        sub_r = compute_empirical_r_index(sub_labels) if sub_labels else {}
        sub_target = sub_r.get(target_regime, 0.0)
        rel_erosion = (
            ((ref_target - sub_target) / ref_target) * 100.0 if ref_target > 1e-12 else 0.0
        )
        strata.append(
            {
                "stratum": bin_name,
                "kappa_b_min": lo,
                "kappa_b_max": None if hi == float("inf") else hi,
                "n_samples": len(sub_labels),
                "target_regime_fraction": round(sub_target, 5),
                "burden_collapse_fraction": round(sub_r.get("burden_collapse", 0.0), 5),
                "monostable_fraction": round(sub_r.get("monostable", 0.0), 5),
                "relative_erosion_vs_near_zero_pct": round(rel_erosion, 2),
            }
        )

    overall_rel_erosion = (
        ((ref_target - overall_target) / ref_target) * 100.0 if ref_target > 1e-12 else 0.0
    )

    return {
        "target_regime": target_regime,
        "n_total": n_total,
        "near_zero_reference": {
            "threshold": near_zero_thresh,
            "n_samples": len(ref_labels),
            "target_regime_fraction": round(ref_target, 5),
            "burden_collapse_fraction": round(ref_r.get("burden_collapse", 0.0), 5),
        },
        "overall": {
            "target_regime_fraction": round(overall_target, 5),
            "burden_collapse_fraction": round(overall_r.get("burden_collapse", 0.0), 5),
            "relative_erosion_vs_near_zero_pct": round(overall_rel_erosion, 2),
        },
        "kappa_b_strata": strata,
    }

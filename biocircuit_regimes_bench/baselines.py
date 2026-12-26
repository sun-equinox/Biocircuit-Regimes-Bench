"""Lightweight SciML Baselines for Biocircuit-Regimes-Bench (Colab A100 execution).

Baseline 1: Regime & Bifurcation Classification
  - XGBoost (gradient-boosted trees on log-transformed parameter features)
  - Residual MLP (PyTorch on A100 GPU)
  Evaluates Macro-F1, Balanced Accuracy, and ID -> OOD generalization gap.

Baseline 2: Conditional Inverse Parameter Design + Real ODE Closed-Loop Verification
  - Trains a Conditional Variational Autoencoder (cVAE) in PyTorch to map
    (target regime one-hot, target physical observable e.g. osc_period / ss_separation) -> parameter vector theta.
  - Feeds proposed parameters directly back into `solve_batch_ode_jax` + `classify_circuit_run`
    to compute true **ODE-Verified Design Success Rate**.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .circuits import CIRCUIT_SPECS
from .classifier import classify_circuit_run
from .solver import solve_batch_ode_jax


def transform_params_to_features(circuit_id: str, params_matrix) -> object:
    """Normalize log-scale parameters to log10 and linearly standardize to [0, 1]."""
    import numpy as np

    spec = CIRCUIT_SPECS[circuit_id]
    arr = np.asarray(params_matrix, dtype=np.float64)
    feats = np.empty_like(arr, dtype=np.float32)
    for j, p in enumerate(spec.params):
        if p.scale == "log":
            lo, hi = math.log10(p.low), math.log10(p.high)
            feats[:, j] = ((np.log10(np.clip(arr[:, j], p.low, p.high)) - lo) / (hi - lo)).astype(np.float32)
        else:
            feats[:, j] = ((np.clip(arr[:, j], p.low, p.high) - p.low) / (p.high - p.low)).astype(np.float32)
    return feats


def inverse_transform_features(circuit_id: str, feats_matrix) -> object:
    """Map [0, 1] normalized features back into physical biological parameter bounds."""
    import numpy as np

    spec = CIRCUIT_SPECS[circuit_id]
    arr = np.clip(np.asarray(feats_matrix, dtype=np.float64), 0.0, 1.0)
    params = np.empty_like(arr, dtype=np.float64)
    for j, p in enumerate(spec.params):
        if p.scale == "log":
            lo, hi = math.log10(p.low), math.log10(p.high)
            params[:, j] = np.power(10.0, lo + arr[:, j] * (hi - lo))
        else:
            params[:, j] = p.low + arr[:, j] * (p.high - p.low)
    return params


ARTIFACT_LABELS = frozenset({"diverged", "unconverged_transient"})


def evaluate_regime_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    exclude_artifacts: bool = True,
) -> Dict[str, float]:
    """Evaluate predicted regime labels against ground truth (Macro-F1 & Balanced Accuracy)."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    pairs = [
        (yt, yp)
        for yt, yp in zip(y_true, y_pred)
        if not (exclude_artifacts and yt in ARTIFACT_LABELS)
    ]
    if not pairs:
        return {"macro_f1": float("nan"), "balanced_accuracy": float("nan"), "n_eval": 0}
    yt_f, yp_f = zip(*pairs)
    return {
        "macro_f1": round(float(f1_score(yt_f, yp_f, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt_f, yp_f)), 4),
        "n_eval": len(pairs),
    }


def run_classification_baselines(
    circuit_id: str,
    df,
    seed: int = 42,
    exclude_artifacts: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Run Baseline 1 (XGBoost + Residual MLP) on ID and OOD splits using val splits for selection.

    Parameters
    ----------
    exclude_artifacts : bool
        When True (recommended), drops numerical artifact labels (`diverged`,
        `unconverged_transient`) before training/evaluation so rare solver artifacts
        do not distort Macro-F1. Set to False to reproduce raw all-label v0.1 scores.
    """
    import copy
    import numpy as np
    import torch
    import torch.nn as nn
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBClassifier

    spec = CIRCUIT_SPECS[circuit_id]
    param_cols = [p.name for p in spec.params]
    work_df = (
        df[~df["regime_label"].isin(ARTIFACT_LABELS)].reset_index(drop=True)
        if exclude_artifacts
        else df
    )
    X_all = transform_params_to_features(circuit_id, work_df[param_cols].to_numpy())
    le = LabelEncoder()
    y_all = le.fit_transform(work_df["regime_label"].to_numpy())
    n_classes = len(le.classes_)

    results: Dict[str, Dict[str, float]] = {}

    for split_mode, split_col, tr_name, va_name, te_name in (
        ("in_distribution", "split_id", "train", "val", "test"),
        ("ood_parameter", "split_ood", "ood_train", "ood_val", "ood_test"),
    ):
        tr_mask = (work_df[split_col] == tr_name).to_numpy()
        va_mask = (work_df[split_col] == va_name).to_numpy()
        te_mask = (work_df[split_col] == te_name).to_numpy()
        X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
        X_va, y_va = X_all[va_mask], y_all[va_mask]
        X_te, y_te = X_all[te_mask], y_all[te_mask]

        present = np.unique(y_tr)
        if len(present) < 2:
            results[split_mode] = {
                "xgb_macro_f1": float("nan"),
                "xgb_bal_acc": float("nan"),
                "mlp_macro_f1": float("nan"),
                "mlp_bal_acc": float("nan"),
            }
            continue

        # 1A. XGBoost (early-stopped on validation split when valid)
        remap = {c: i for i, c in enumerate(present)}
        y_tr_m = np.array([remap[c] for c in y_tr])
        va_in_present = np.isin(y_va, present)
        has_val = int(np.sum(va_in_present)) > 0
        xgb = XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.9,
            tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=seed,
            eval_metric="mlogloss",
            early_stopping_rounds=25 if has_val else None,
        )
        if has_val:
            y_va_m = np.array([remap[c] for c in y_va[va_in_present]])
            xgb.fit(X_tr, y_tr_m, eval_set=[(X_va[va_in_present], y_va_m)], verbose=False)
        else:
            xgb.fit(X_tr, y_tr_m)
        pred_m = xgb.predict(X_te)
        pred_xgb = np.array([present[i] for i in pred_m])
        xgb_f1 = float(f1_score(y_te, pred_xgb, average="macro", zero_division=0))
        xgb_ba = float(balanced_accuracy_score(y_te, pred_xgb))

        # 1B. Residual MLP (PyTorch, best-val-F1 checkpoint selection)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)

        class ResMLP(nn.Module):
            def __init__(self, d_in: int, d_out: int, hidden: int = 256):
                super().__init__()
                self.in_proj = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU())
                self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                self.head = nn.Linear(hidden, d_out)

            def forward(self, x):
                h = self.in_proj(x)
                h = h + self.block1(h)
                h = h + self.block2(h)
                return self.head(h)

        model = ResMLP(X_tr.shape[1], n_classes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()

        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.int64))
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True)
        best_val_f1 = -1.0
        best_state = copy.deepcopy(model.state_dict())

        for _ in range(24):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
            if len(X_va) > 0:
                model.eval()
                with torch.no_grad():
                    va_logits = model(torch.from_numpy(X_va).to(device)).cpu().numpy()
                va_f1 = float(f1_score(y_va, np.argmax(va_logits, axis=1), average="macro", zero_division=0))
                if va_f1 > best_val_f1:
                    best_val_f1 = va_f1
                    best_state = copy.deepcopy(model.state_dict())
            else:
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(X_te).to(device)).cpu().numpy()
        pred_mlp = np.argmax(logits, axis=1)
        mlp_f1 = float(f1_score(y_te, pred_mlp, average="macro", zero_division=0))
        mlp_ba = float(balanced_accuracy_score(y_te, pred_mlp))

        results[split_mode] = {
            "xgb_macro_f1": round(xgb_f1, 4),
            "xgb_bal_acc": round(xgb_ba, 4),
            "mlp_macro_f1": round(mlp_f1, 4),
            "mlp_bal_acc": round(mlp_ba, 4),
        }

    return results


def run_inverse_design_cvae_baseline(
    circuit_id: str,
    df,
    target_regime: str,
    n_design_samples: int = 256,
    seed: int = 42,
) -> Dict[str, float]:
    """Baseline 2: Conditional VAE inverse design + real Diffrax ODE closed-loop verification."""
    import numpy as np
    import torch
    import torch.nn as nn

    spec = CIRCUIT_SPECS[circuit_id]
    param_cols = [p.name for p in spec.params]
    tr_df = df[df["split_id"] == "train"].reset_index(drop=True)
    target_df = tr_df[tr_df["regime_label"] == target_regime]

    if len(target_df) < 32:
        return {
            "target_regime": target_regime,
            "train_count": int(len(target_df)),
            "ode_verified_success_rate": float("nan"),
        }

    # Condition vector: normalized target physical observable (period for oscillation, ss_separation for bistable, peak_amplitude for pulse)
    if target_regime == "sustained_oscillation":
        obs_col = "osc_period"
    elif target_regime == "bistable":
        obs_col = "ss_separation"
    elif target_regime == "adaptation_pulse":
        obs_col = "peak_amplitude"
    else:
        obs_col = "final_growth_ratio"

    X_tr = transform_params_to_features(circuit_id, target_df[param_cols].to_numpy())
    cond_raw = target_df[obs_col].to_numpy(dtype=np.float32)
    cond_log = np.log1p(np.maximum(cond_raw, 0.0))
    c_mean, c_std = float(np.mean(cond_log)), float(np.std(cond_log) + 1e-6)
    C_tr = ((cond_log - c_mean) / c_std).reshape(-1, 1)

    d_x = X_tr.shape[1]
    d_z = max(4, d_x // 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    class ConditionalVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_x + 1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
            self.mu = nn.Linear(128, d_z)
            self.logvar = nn.Linear(128, d_z)
            self.dec = nn.Sequential(nn.Linear(d_z + 1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, d_x), nn.Sigmoid())

        def forward(self, x, c):
            h = self.enc(torch.cat([x, c], dim=-1))
            mu, lv = self.mu(h), self.logvar(h)
            std = torch.exp(0.5 * lv)
            z = mu + std * torch.randn_like(std)
            x_hat = self.dec(torch.cat([z, c], dim=-1))
            return x_hat, mu, lv

    cvae = ConditionalVAE().to(device)
    opt = torch.optim.Adam(cvae.parameters(), lr=2e-3)
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(C_tr))
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)

    cvae.train()
    for _ in range(30):
        for xb, cb in loader:
            xb, cb = xb.to(device), cb.to(device)
            x_hat, mu, lv = cvae(xb, cb)
            recon = nn.functional.mse_loss(x_hat, xb)
            kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
            loss = recon + 0.02 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Sample target observable values from held-out test set of the target regime
    te_df = df[(df["split_id"] == "test") & (df["regime_label"] == target_regime)]
    if len(te_df) == 0:
        te_df = target_df
    rng = np.random.default_rng(seed)
    chosen_obs = rng.choice(te_df[obs_col].to_numpy(dtype=np.float32), size=n_design_samples, replace=True)
    chosen_c = ((np.log1p(np.maximum(chosen_obs, 0.0)) - c_mean) / c_std).reshape(-1, 1).astype(np.float32)

    cvae.eval()
    with torch.no_grad():
        z_sample = torch.randn(n_design_samples, d_z, device=device)
        c_tensor = torch.from_numpy(chosen_c).to(device)
        x_gen = cvae.dec(torch.cat([z_sample, c_tensor], dim=-1)).cpu().numpy()

    params_gen = inverse_transform_features(circuit_id, x_gen).tolist()

    # Closed-loop ground-truth re-simulation via Diffrax float64
    ts, trajs, div, eigs = solve_batch_ode_jax(circuit_id, params_gen)
    n_success = 0
    rel_errors: List[float] = []
    for i in range(n_design_samples):
        res = classify_circuit_run(
            circuit_id,
            params_gen[i],
            ts.tolist(),
            trajs[i].tolist(),
            div[i].tolist(),
            eigs[i].tolist(),
        )
        if res.regime_label == target_regime:
            n_success += 1
            actual_val = float(getattr(res, obs_col))
            rel_err = abs(actual_val - float(chosen_obs[i])) / max(abs(float(chosen_obs[i])), 1e-2)
            rel_errors.append(min(rel_err, 5.0))

    return {
        "target_regime": target_regime,
        "observable": obs_col,
        "train_count": int(len(target_df)),
        "n_evaluated": int(n_design_samples),
        "ode_verified_success_rate": round(n_success / max(n_design_samples, 1), 4),
        "median_observable_rel_error": round(float(np.median(rel_errors)), 4) if rel_errors else float("nan"),
    }

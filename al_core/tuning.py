from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Literal

import numpy as np
import optuna
import pandas as pd

from al_core.clustering import cluster_embeddings


@dataclass(frozen=True)
class TuningTrialResult:
    """Результат оптимизации гиперпараметров кластеризации через Optuna (TPESampler)."""

    best_params: dict[str, Any]
    best_score: float
    metric_name: str
    n_trials: int
    trials_df: pd.DataFrame


def _validate_tuning_inputs(features: np.ndarray, n_trials: int) -> np.ndarray:
    """Проверяет матрицу признаков и число триалов перед запуском Optuna."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] == 0:
        raise ValueError(
            f"Expected 2D feature matrix with at least 3 rows and 1 feature, got shape {arr.shape}."
        )
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}.")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def tune_clustering_with_optuna(
    features: np.ndarray,
    algorithm: Literal["kmeans", "hdbscan"] = "kmeans",
    metric: Literal["silhouette", "calinski_harabasz", "davies_bouldin"] = "silhouette",
    n_trials: int = 25,
    seed: int = 42,
    timeout: float | None = None,
) -> TuningTrialResult:
    """Подбирает гиперпараметры кластеризации через optuna.samplers.TPESampler(seed=seed)."""
    feats = _validate_tuning_inputs(features, n_trials=n_trials)
    n_samples = feats.shape[0]
    algo = algorithm.lower().strip()
    metric_clean = metric.lower().strip()

    if algo not in {"kmeans", "hdbscan"}:
        raise ValueError(f"Unsupported clustering algorithm '{algorithm}'.")
    if metric_clean not in {"silhouette", "calinski_harabasz", "davies_bouldin"}:
        raise ValueError(f"Unsupported clustering metric '{metric}'.")

    # Для davies_bouldin минимизируем значение, для silhouette и calinski_harabasz максимизируем
    direction = "minimize" if metric_clean == "davies_bouldin" else "maximize"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logging.getLogger("optuna").setLevel(logging.WARNING)

    max_k = min(30, max(2, n_samples - 1))
    min_k = 2
    max_mcs = min(200, max(3, n_samples // 3))
    min_mcs = 2

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction=direction, sampler=sampler)

    def _objective(trial: optuna.Trial) -> float:
        if algo == "kmeans":
            k_val = trial.suggest_int("n_clusters", min_k, max_k)
            res = cluster_embeddings(
                feats,
                algorithm="kmeans",
                n_clusters=k_val,
                random_state=seed,
            )
            score = float(res.metrics.get(metric_clean, float("nan")))
        else:
            mcs_val = trial.suggest_int("min_cluster_size", min_mcs, max_mcs)
            k_fallback = trial.suggest_int("fallback_n_clusters", min_k, max_k)
            noise_cap = trial.suggest_float("max_noise_ratio", 0.1, 0.7)
            res = cluster_embeddings(
                feats,
                algorithm="hdbscan",
                n_clusters=k_fallback,
                min_cluster_size=mcs_val,
                max_noise_ratio=noise_cap,
                random_state=seed,
            )
            score = float(res.metrics.get(metric_clean, float("nan")))

        trial.set_user_attr("used_fallback", bool(res.used_fallback))
        trial.set_user_attr("noise_ratio", float(res.noise_ratio))

        if np.isnan(score) or np.isinf(score):
            return float("inf") if direction == "minimize" else float("-inf")
        return score

    study.optimize(_objective, n_trials=n_trials, timeout=timeout)

    completed_trials = [
        t for t in study.trials if t.value is not None and np.isfinite(float(t.value))
    ]
    if completed_trials:
        best_params = dict(study.best_params)
        best_score = float(study.best_value)
    else:
        best_params = {"n_clusters": min_k} if algo == "kmeans" else {"min_cluster_size": min_mcs}
        best_score = float("nan")

    rows: list[dict[str, Any]] = []
    for t in study.trials:
        row: dict[str, Any] = {
            "trial_number": int(t.number),
            "state": str(t.state.name),
            "value": float(t.value) if t.value is not None else float("nan"),
            "used_fallback": bool(t.user_attrs.get("used_fallback", False)),
            "noise_ratio": float(t.user_attrs.get("noise_ratio", float("nan"))),
        }
        for param_k, param_v in t.params.items():
            row[f"param_{param_k}"] = param_v
        rows.append(row)

    trials_df = pd.DataFrame(rows)

    return TuningTrialResult(
        best_params=best_params,
        best_score=best_score,
        metric_name=metric_clean,
        n_trials=int(len(study.trials)),
        trials_df=trials_df,
    )
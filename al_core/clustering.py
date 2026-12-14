from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


@dataclass(frozen=True)
class ClusteringResult:
    """Результат кластеризации матрицы признаков с метриками качества и флагом фолбэка."""

    labels: np.ndarray
    centroids: np.ndarray | None
    noise_ratio: float
    used_fallback: bool
    metrics: dict[str, float]


def _validate_features(features: np.ndarray) -> np.ndarray:
    """Проверяет и приводит матрицу признаков к 2D массиву float64 для устойчивых расчётов."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Feature matrix must be non-empty, got shape {arr.shape}.")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_centroids(features: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    """Вычисляет центроиды для всех неотрицательных меток кластеров (исключая шум -1)."""
    unique_clusters = sorted(int(c) for c in np.unique(labels) if int(c) >= 0)
    if not unique_clusters:
        return None
    centroids = np.vstack(
        [np.mean(features[labels == c], axis=0) for c in unique_clusters]
    ).astype(np.float32, copy=False)
    return centroids


def compute_clustering_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool = True,
) -> dict[str, float]:
    """Вычисляет silhouette, calinski_harabasz и davies_bouldin с защитой от вырожденных случаев."""
    feats = _validate_features(features)
    lbls = np.asarray(labels, dtype=np.int64).ravel()

    if len(lbls) != feats.shape[0]:
        raise ValueError(
            f"Labels length ({len(lbls)}) does not match features rows ({feats.shape[0]})."
        )

    if exclude_noise:
        valid_mask = lbls >= 0
        eval_feats = feats[valid_mask]
        eval_labels = lbls[valid_mask]
    else:
        eval_feats = feats
        eval_labels = lbls

    n_eval = eval_feats.shape[0]
    unique_eval = np.unique(eval_labels)
    n_clusters = len(unique_eval)

    if n_eval < 3 or n_clusters < 2 or n_clusters >= n_eval:
        return {
            "silhouette": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
        }

    # Для больших выборок (например ~60k) ограничиваем выборку силуэта для предсказуемого времени расчёта
    if n_eval > 10000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(n_eval, size=10000, replace=False)
        s_feats = eval_feats[sample_idx]
        s_labels = eval_labels[sample_idx]
        if len(np.unique(s_labels)) >= 2 and len(np.unique(s_labels)) < len(s_labels):
            sil = float(silhouette_score(s_feats, s_labels, metric="euclidean"))
        else:
            sil = float("nan")
    else:
        sil = float(silhouette_score(eval_feats, eval_labels, metric="euclidean"))

    ch = float(calinski_harabasz_score(eval_feats, eval_labels))
    db = float(davies_bouldin_score(eval_feats, eval_labels))

    return {
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
    }


def _run_kmeans(
    features: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Запускает K-Means и возвращает (labels, centroids)."""
    n_samples = features.shape[0]
    k = max(1, min(int(n_clusters), n_samples))
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(features).astype(np.int64, copy=False)
    centroids = np.asarray(model.cluster_centers_, dtype=np.float32)
    return labels, centroids


def cluster_embeddings(
    features: np.ndarray,
    algorithm: Literal["kmeans", "hdbscan"] = "kmeans",
    n_clusters: int = 8,
    min_cluster_size: int = 15,
    max_noise_ratio: float = 0.35,
    random_state: int = 42,
) -> ClusteringResult:
    """Выполняет кластеризацию через K-Means или HDBSCAN с проверкой noise_ratio и фолбэком на K-Means."""
    feats = _validate_features(features)
    n_samples = feats.shape[0]
    algo = algorithm.lower().strip()

    if algo == "kmeans":
        labels, centroids = _run_kmeans(feats, n_clusters=n_clusters, random_state=random_state)
        noise_ratio = float(np.mean(labels < 0))
        metrics = compute_clustering_metrics(feats, labels, exclude_noise=True)
        return ClusteringResult(
            labels=labels,
            centroids=centroids,
            noise_ratio=noise_ratio,
            used_fallback=False,
            metrics=metrics,
        )

    if algo == "hdbscan":
        if not (0.0 <= max_noise_ratio <= 1.0):
            raise ValueError(f"max_noise_ratio must be in [0.0, 1.0], got {max_noise_ratio}.")

        try:
            import hdbscan  # type: ignore[import-not-found]
        except ImportError:
            fallback_labels, fallback_centroids = _run_kmeans(
                feats, n_clusters=n_clusters, random_state=random_state
            )
            fallback_metrics = compute_clustering_metrics(feats, fallback_labels, exclude_noise=True)
            return ClusteringResult(
                labels=fallback_labels,
                centroids=fallback_centroids,
                noise_ratio=float(np.mean(fallback_labels < 0)),
                used_fallback=True,
                metrics=fallback_metrics,
            )

        effective_min_size = max(2, min(int(min_cluster_size), n_samples))
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=effective_min_size,
            core_dist_n_jobs=1,
        )
        raw_labels = np.asarray(clusterer.fit_predict(feats), dtype=np.int64)
        noise_ratio = float(np.mean(raw_labels < 0))
        n_found_clusters = len([c for c in np.unique(raw_labels) if int(c) >= 0])

        if noise_ratio > max_noise_ratio or n_found_clusters < 2:
            fallback_labels, fallback_centroids = _run_kmeans(
                feats, n_clusters=n_clusters, random_state=random_state
            )
            fallback_metrics = compute_clustering_metrics(feats, fallback_labels, exclude_noise=True)
            return ClusteringResult(
                labels=fallback_labels,
                centroids=fallback_centroids,
                noise_ratio=float(np.mean(fallback_labels < 0)),
                used_fallback=True,
                metrics=fallback_metrics,
            )

        centroids = _compute_centroids(feats, raw_labels)
        metrics = compute_clustering_metrics(feats, raw_labels, exclude_noise=True)
        return ClusteringResult(
            labels=raw_labels,
            centroids=centroids,
            noise_ratio=noise_ratio,
            used_fallback=False,
            metrics=metrics,
        )

    raise ValueError(f"Unsupported clustering algorithm '{algorithm}'.")


def rank_cluster_representatives(
    features: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray | None = None,
    mode: Literal["nearest_centroid", "farthest_centroid", "noise_first"] = "nearest_centroid",
) -> dict[int, np.ndarray]:
    """Ранжирует индексы строк внутри каждого кластера (и шума -1) по дистанции до центроида."""
    feats = _validate_features(features)
    lbls = np.asarray(labels, dtype=np.int64).ravel()

    if len(lbls) != feats.shape[0]:
        raise ValueError(
            f"Labels length ({len(lbls)}) does not match features rows ({feats.shape[0]})."
        )

    computed_centroids = centroids
    if computed_centroids is None:
        computed_centroids = _compute_centroids(feats, lbls)

    unique_labels = sorted(int(c) for c in np.unique(lbls))
    cluster_ids_sorted = sorted(c for c in unique_labels if c >= 0)
    cluster_pos_map = {cid: idx for idx, cid in enumerate(cluster_ids_sorted)}

    ranked_by_group: dict[int, np.ndarray] = {}
    mode_clean = mode.lower().strip()

    for label_val in unique_labels:
        indices = np.flatnonzero(lbls == label_val).astype(np.int64)
        if len(indices) == 0:
            ranked_by_group[label_val] = indices
            continue

        if label_val < 0 or computed_centroids is None or label_val not in cluster_pos_map:
            # Для шума (-1) или при отсутствии центроида используем среднее по группе как опорную точку
            ref_point = np.mean(feats[indices], axis=0, keepdims=True)
        else:
            c_pos = cluster_pos_map[label_val]
            if c_pos < computed_centroids.shape[0]:
                ref_point = computed_centroids[c_pos : c_pos + 1].astype(np.float64)
            else:
                ref_point = np.mean(feats[indices], axis=0, keepdims=True)

        dists = np.linalg.norm(feats[indices] - ref_point, axis=1)

        if mode_clean == "nearest_centroid":
            order = np.argsort(dists, kind="mergesort")
        elif mode_clean in {"farthest_centroid", "noise_first"}:
            order = np.argsort(-dists, kind="mergesort")
        else:
            raise ValueError(f"Unsupported ranking mode '{mode}'.")

        ranked_by_group[label_val] = indices[order]

    return ranked_by_group
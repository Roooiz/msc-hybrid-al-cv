from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


@dataclass(frozen=True)
class ReductionResult:
    """Результат снижения размерности матрицы признаков (PCA или проекция)."""

    coords: np.ndarray
    explained_variance_ratio: np.ndarray
    cumulative_variance: float
    n_components: int


def _validate_2d_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Проверяет и приводит входную матрицу эмбеддингов к двумерному массиву float32."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Embeddings array must be non-empty, got shape {arr.shape}.")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def fit_transform_pca(
    embeddings: np.ndarray,
    n_components: int = 50,
    target_variance: float | None = None,
    random_state: int = 42,
) -> ReductionResult:
    """Вычисляет PCA с контролем доли объяснённой дисперсии (explained_variance_ratio_.sum())."""
    arr = _validate_2d_embeddings(embeddings)
    n_samples, n_features = arr.shape
    max_possible = max(1, min(n_samples, n_features))

    if target_variance is not None:
        if not (0.0 < target_variance <= 1.0):
            raise ValueError(f"target_variance must be in (0.0, 1.0], got {target_variance}.")
        k = min(max_possible, max(1, int(n_components)))
        pca = PCA(n_components=k, random_state=random_state)
        transformed = pca.fit_transform(arr)
        ratios = np.asarray(pca.explained_variance_ratio_, dtype=np.float32)

        if float(np.sum(ratios)) >= target_variance or k == max_possible:
            coords = np.asarray(transformed, dtype=np.float32)
            cum_var = float(np.clip(np.sum(ratios), 0.0, 1.0))
            return ReductionResult(
                coords=coords,
                explained_variance_ratio=ratios,
                cumulative_variance=cum_var,
                n_components=int(coords.shape[1]),
            )

        # Если при стартовом k накопленная дисперсия ниже target_variance, расширяем число компонент
        for candidate_k in range(k + 1, max_possible + 1):
            pca_try = PCA(n_components=candidate_k, random_state=random_state)
            transformed_try = pca_try.fit_transform(arr)
            ratios_try = np.asarray(pca_try.explained_variance_ratio_, dtype=np.float32)
            cum_try = float(np.sum(ratios_try))
            if cum_try >= target_variance or candidate_k == max_possible:
                return ReductionResult(
                    coords=np.asarray(transformed_try, dtype=np.float32),
                    explained_variance_ratio=ratios_try,
                    cumulative_variance=float(np.clip(cum_try, 0.0, 1.0)),
                    n_components=int(transformed_try.shape[1]),
                )

    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}.")

    effective_k = min(int(n_components), max_possible)
    pca = PCA(n_components=effective_k, random_state=random_state)
    coords = pca.fit_transform(arr).astype(np.float32, copy=False)
    ratios = np.asarray(pca.explained_variance_ratio_, dtype=np.float32)
    cum_var = float(np.clip(np.sum(ratios), 0.0, 1.0))

    return ReductionResult(
        coords=coords,
        explained_variance_ratio=ratios,
        cumulative_variance=cum_var,
        n_components=int(coords.shape[1]),
    )


def project_for_visualization(
    embeddings: np.ndarray,
    method: Literal["pca", "umap", "tsne"] = "pca",
    n_components: int = 2,
    max_points: int = 10000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Строит 2D/3D проекцию для визуализации с контролем числа точек и возвращает (coords, sampled_indices)."""
    arr = _validate_2d_embeddings(embeddings)
    if n_components not in (2, 3):
        raise ValueError(f"n_components for visualization must be 2 or 3, got {n_components}.")
    if max_points <= 0:
        raise ValueError(f"max_points must be positive, got {max_points}.")

    n_samples = arr.shape[0]
    if n_samples > max_points:
        rng = np.random.default_rng(random_state)
        sampled_indices = np.sort(
            rng.choice(n_samples, size=max_points, replace=False).astype(np.int64)
        )
    else:
        sampled_indices = np.arange(n_samples, dtype=np.int64)

    subset = arr[sampled_indices]
    m = method.lower().strip()

    if m == "pca":
        pca_res = fit_transform_pca(subset, n_components=n_components, random_state=random_state)
        coords = pca_res.coords
        if coords.shape[1] < n_components:
            pad = np.zeros((coords.shape[0], n_components - coords.shape[1]), dtype=np.float32)
            coords = np.hstack([coords, pad])
        return coords[:, :n_components].astype(np.float32, copy=False), sampled_indices

    if m == "umap":
        try:
            import umap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "UMAP backend is not installed. Install 'umap-learn' or use method='pca' / 'tsne'."
            ) from exc

        reducer = umap.UMAP(
            n_components=n_components,
            random_state=random_state,
            n_jobs=1,
        )
        coords = np.asarray(reducer.fit_transform(subset), dtype=np.float32)
        return coords, sampled_indices

    if m == "tsne":
        n_sub = subset.shape[0]
        if n_sub < 2:
            coords = np.zeros((n_sub, n_components), dtype=np.float32)
            return coords, sampled_indices

        perplexity = float(min(30.0, max(2.0, (n_sub - 1) / 3.0)))
        if perplexity >= n_sub:
            perplexity = float(max(1.0, n_sub - 1))

        tsne_kwargs: dict[str, Any] = {
            "n_components": n_components,
            "perplexity": perplexity,
            "init": "pca" if subset.shape[1] >= n_components and n_sub > n_components else "random",
            "random_state": random_state,
        }
        tsne = TSNE(**tsne_kwargs)
        coords = np.asarray(tsne.fit_transform(subset), dtype=np.float32)
        return coords, sampled_indices

    raise ValueError(f"Unsupported visualization projection method '{method}'.")
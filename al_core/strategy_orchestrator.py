from __future__ import annotations

from typing import Literal, Mapping, Sequence

import numpy as np

from al_core.datamix_selector import select_datamix_positions
from al_core.diversity_selector import (
    select_cluster_or_outliers_positions,
    select_diversity_fps_positions,
)
from al_core.uncertainty_selector import select_uncertainty_positions


def resolve_budget(pool_size: int, budget: float | int) -> int:
    """Переводит долю бюджета (0 < budget <= 1.0) или размер батча (int) в число объектов [0, pool_size]."""
    if pool_size <= 0:
        return 0

    if isinstance(budget, (bool, np.bool_)):
        raise ValueError("budget must be a float ratio or an integer batch size, not bool.")

    if isinstance(budget, (int, np.integer)):
        target = int(budget)
        if target < 0:
            raise ValueError(f"budget must be non-negative, got {budget}.")
        return int(np.clip(target, 0, pool_size))

    if isinstance(budget, (float, np.floating)):
        ratio = float(budget)
        if np.isnan(ratio) or np.isinf(ratio) or ratio < 0.0:
            raise ValueError(f"budget ratio must be non-negative and finite, got {budget}.")
        if ratio <= 1.0:
            target = int(np.floor(pool_size * ratio))
            if ratio > 0.0 and target == 0:
                target = 1
        else:
            target = int(np.floor(ratio))
        return int(np.clip(target, 0, pool_size))

    raise TypeError(f"Unsupported budget type: {type(budget).__name__}.")


def _allocate_counts_with_remainders(total: int, weights: Sequence[float]) -> list[int]:
    """Распределяет целое число total по весам с балансировкой остатков округления (rem_q < 0)."""
    if total <= 0:
        return [0 for _ in weights]
    if len(weights) == 0:
        return []

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0:
        w_arr = np.full(len(weights), 1.0 / float(len(weights)), dtype=np.float64)
    else:
        w_arr = w_arr / w_sum

    exact = w_arr * float(total)
    counts = np.floor(exact).astype(np.int64)
    remainders = exact - counts.astype(np.float64)

    diff = int(total - int(np.sum(counts)))
    if diff > 0:
        order = np.argsort(-remainders, kind="mergesort")
        for idx in order[:diff]:
            counts[idx] += 1
    elif diff < 0:
        order = np.argsort(remainders, kind="mergesort")
        for idx in order:
            rem_q = float(remainders[idx])
            if rem_q < 0.0 and counts[idx] > 0:
                counts[idx] -= 1
                diff += 1
                if diff == 0:
                    break
        if diff < 0:
            for idx in order:
                if counts[idx] > 0:
                    counts[idx] -= 1
                    diff += 1
                    if diff == 0:
                        break

    return [int(c) for c in counts]


def _pick_from_pool(
    pool_indices: np.ndarray,
    k: int,
    rng: np.random.Generator,
    already_picked: set[int],
) -> list[int]:
    """Выбирает до k уникальных позиций из pool_indices, не пересекающихся с already_picked."""
    if k <= 0:
        return []
    candidates = [int(i) for i in pool_indices.tolist() if int(i) not in already_picked]
    if not candidates:
        return []
    take = min(int(k), len(candidates))
    chosen = rng.choice(np.asarray(candidates, dtype=np.int64), size=take, replace=False)
    picked_list = [int(x) for x in np.atleast_1d(chosen).tolist()]
    already_picked.update(picked_list)
    return picked_list


def select_batch(
    pool_row_ids: np.ndarray,
    budget: float | int,
    strategy: Literal[
        "random",
        "uncertainty",
        "diversity_fps",
        "cluster_centers",
        "outliers",
        "datamix",
    ] = "uncertainty",
    features: np.ndarray | None = None,
    uncertainty_scores: np.ndarray | None = None,
    cluster_labels: np.ndarray | None = None,
    buckets: Mapping[str, np.ndarray] | None = None,
    classes: Sequence[str] | None = None,
    quotas: Mapping[str, float] | None = None,
    seed: int = 42,
    diversity_in_buckets: bool = False,
    pool_multiplier: int = 4,
    stratify_by_class: bool = True,
    probs: np.ndarray | None = None,
    true_labels: Sequence[str | int] | None = None,
    class_names: Sequence[str] | None = None,
    easy_quantile: float = 0.25,
    diversity_buckets: Sequence[str] = ("uncertain", "error", "easy"),
) -> np.ndarray:
    """Оркестратор отбора row_id из пула по выбранной стратегии активного обучения."""
    ids_arr = np.asarray(pool_row_ids, dtype=np.int64).ravel()
    n_pool = int(len(ids_arr))
    target_k = resolve_budget(n_pool, budget)
    if target_k == 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    strat = strategy.lower().strip()
    picked_positions: set[int] = set()

    if strat == "random":
        chosen_pos = rng.choice(np.arange(n_pool, dtype=np.int64), size=target_k, replace=False)
        return ids_arr[np.asarray(chosen_pos, dtype=np.int64)]

    if strat == "uncertainty":
        if uncertainty_scores is None:
            raise ValueError("uncertainty_scores is required when strategy='uncertainty'.")
        top_pos = select_uncertainty_positions(
            uncertainty_scores=uncertainty_scores,
            n_pool=n_pool,
            target_k=target_k,
        )
        return ids_arr[top_pos]

    if strat == "diversity_fps":
        if features is None:
            raise ValueError("features is required when strategy='diversity_fps'.")
        feats = np.asarray(features, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[0] != n_pool:
            raise ValueError(
                f"features shape {feats.shape} does not match pool size {n_pool}."
            )
        fps_pos = select_diversity_fps_positions(feats, target_k=target_k, seed=seed)
        return ids_arr[fps_pos]

    if strat in {"cluster_centers", "outliers"}:
        if features is None or cluster_labels is None:
            raise ValueError(
                f"features and cluster_labels are required when strategy='{strat}'."
            )
        ordered_pos = select_cluster_or_outliers_positions(
            mode=strat,  # type: ignore[arg-type]
            features=features,
            cluster_labels=cluster_labels,
            target_k=target_k,
            rng=rng,
            picked_positions=picked_positions,
            pick_from_pool_fn=_pick_from_pool,
        )
        return ids_arr[np.asarray(ordered_pos[:target_k], dtype=np.int64)]

    if strat == "datamix":
        fallback_unc = select_datamix_positions(
            ids_arr=ids_arr,
            target_k=target_k,
            rng=rng,
            picked_positions=picked_positions,
            allocate_counts_fn=_allocate_counts_with_remainders,
            pick_from_pool_fn=_pick_from_pool,
            features=features,
            uncertainty_scores=uncertainty_scores,
            buckets=buckets,
            classes=classes,
            quotas=quotas,
            diversity_in_buckets=diversity_in_buckets,
            pool_multiplier=pool_multiplier,
            stratify_by_class=stratify_by_class,
            probs=probs,
            true_labels=true_labels,
            class_names=class_names,
            easy_quantile=easy_quantile,
            diversity_buckets=diversity_buckets,
        )
        if len(picked_positions) < target_k:
            if fallback_unc is not None:
                fallback_order = np.argsort(-fallback_unc, kind="mergesort")
            else:
                fallback_order = np.arange(n_pool, dtype=np.int64)
            _pick_from_pool(fallback_order, target_k - len(picked_positions), rng, picked_positions)

        return ids_arr[np.asarray(sorted(picked_positions), dtype=np.int64)]

    raise ValueError(f"Unsupported selection strategy '{strategy}'.")
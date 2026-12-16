from __future__ import annotations

from typing import Callable, Literal, Sequence

import numpy as np

PickFromPoolFn = Callable[[np.ndarray, int, np.random.Generator, set[int]], list[int]]


def l2_normalize_rows_f64(feats: np.ndarray) -> np.ndarray:
    """Нормализует строки матрицы признаков по L2 для расчёта расстояний в k-center / FPS."""
    cleaned = np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(cleaned, axis=1, keepdims=True)
    safe = np.maximum(norms, 1e-12)
    return np.nan_to_num(cleaned / safe, nan=0.0, posinf=0.0, neginf=0.0)


def farthest_point_sampling(
    features: np.ndarray,
    k: int,
    seed: int = 42,
    initial_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Жадный Farthest Point Sampling (FPS / max-min) по евклидовым расстояниям в пространстве признаков."""
    feats = np.asarray(features, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] == 0 or feats.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D features matrix, got shape {feats.shape}.")

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = feats.shape[0]
    target_k = int(np.clip(int(k), 0, n_samples))
    if target_k == 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    selected_set: set[int] = set()

    if initial_indices is not None:
        for raw_idx in initial_indices:
            idx = int(raw_idx)
            if 0 <= idx < n_samples and idx not in selected_set:
                selected.append(idx)
                selected_set.add(idx)
                if len(selected) == target_k:
                    return np.asarray(selected, dtype=np.int64)

    if len(selected) == 0:
        first_idx = int(rng.integers(0, n_samples))
        selected.append(first_idx)
        selected_set.add(first_idx)

    min_dists = np.full(n_samples, np.inf, dtype=np.float64)
    for anchor_idx in selected:
        diff = feats - feats[anchor_idx]
        dists = np.linalg.norm(diff, axis=1)
        min_dists = np.minimum(min_dists, dists)

    for idx in selected:
        min_dists[idx] = -1.0

    while len(selected) < target_k:
        next_idx = int(np.argmax(min_dists))
        if next_idx in selected_set:
            remaining = [i for i in range(n_samples) if i not in selected_set]
            if not remaining:
                break
            next_idx = int(remaining[0])

        selected.append(next_idx)
        selected_set.add(next_idx)

        diff = feats - feats[next_idx]
        new_dists = np.linalg.norm(diff, axis=1)
        min_dists = np.minimum(min_dists, new_dists)
        for chosen_idx in selected:
            min_dists[chosen_idx] = -1.0

    return np.asarray(selected[:target_k], dtype=np.int64)


def pick_diverse_from_ranked_positions(
    ranked_positions: Sequence[int],
    feats_norm: np.ndarray,
    k: int,
    pool_multiplier: int,
    already_picked: set[int],
) -> list[int]:
    """Farthest-first (k-center) внутри топ-пула k * pool_multiplier с якорем на первом элементе."""
    if k <= 0:
        return []
    candidates = [int(p) for p in ranked_positions if int(p) not in already_picked]
    if not candidates:
        return []

    limit = max(int(k), int(k) * max(1, int(pool_multiplier)))
    pool = candidates[:limit]
    if len(pool) <= int(k):
        picked = list(pool)
        already_picked.update(picked)
        return picked

    sub_feats = feats_norm[np.asarray(pool, dtype=np.int64)]
    selected_local: list[int] = [0]
    selected_local_set: set[int] = {0}

    diff = sub_feats - sub_feats[0]
    min_dist2 = np.sum(diff * diff, axis=1)
    min_dist2[0] = -1.0

    while len(selected_local) < int(k):
        next_local = int(np.argmax(min_dist2))
        if next_local in selected_local_set:
            rem = [i for i in range(len(pool)) if i not in selected_local_set]
            if not rem:
                break
            next_local = rem[0]

        selected_local.append(next_local)
        selected_local_set.add(next_local)

        diff = sub_feats - sub_feats[next_local]
        cand_dist2 = np.sum(diff * diff, axis=1)
        min_dist2 = np.minimum(min_dist2, cand_dist2)
        for idx in selected_local:
            min_dist2[idx] = -1.0

    picked = [pool[loc] for loc in selected_local[: int(k)]]
    already_picked.update(picked)
    return picked


def select_diversity_fps_positions(
    features: np.ndarray,
    target_k: int,
    seed: int = 42,
) -> np.ndarray:
    """Возвращает позиции пула, отобранные через FPS."""
    feats = np.asarray(features, dtype=np.float64)
    return farthest_point_sampling(feats, k=target_k, seed=seed)


def select_cluster_or_outliers_positions(
    mode: Literal["cluster_centers", "outliers"],
    features: np.ndarray,
    cluster_labels: np.ndarray,
    target_k: int,
    rng: np.random.Generator,
    picked_positions: set[int],
    pick_from_pool_fn: PickFromPoolFn,
) -> list[int]:
    """Отбирает до target_k новых позиций по центроидам кластеров или аутлайерам."""
    feats = np.asarray(features, dtype=np.float64)
    labels = np.asarray(cluster_labels, dtype=np.int64).ravel()
    n_pool = feats.shape[0]
    if feats.ndim != 2 or n_pool == 0 or len(labels) != n_pool:
        raise ValueError("Invalid dimensions for features or cluster_labels.")
    if target_k <= 0:
        return []

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    unique_clusters = sorted(int(c) for c in np.unique(labels) if int(c) >= 0)
    centroids_list: list[np.ndarray] = []
    for cid in unique_clusters:
        c_feats = feats[labels == cid]
        centroids_list.append(np.mean(c_feats, axis=0))

    if len(centroids_list) > 0:
        centroids_arr = np.vstack(centroids_list)
        dists_to_own = np.zeros(n_pool, dtype=np.float64)
        c_to_pos = {cid: i for i, cid in enumerate(unique_clusters)}
        global_center: np.ndarray | None = None
        for pos in range(n_pool):
            cid = int(labels[pos])
            if cid in c_to_pos:
                dists_to_own[pos] = float(np.linalg.norm(feats[pos] - centroids_arr[c_to_pos[cid]]))
            else:
                if global_center is None:
                    global_center = np.mean(feats, axis=0)
                dists_to_own[pos] = float(np.linalg.norm(feats[pos] - global_center))
    else:
        global_center = np.mean(feats, axis=0)
        dists_to_own = np.linalg.norm(feats - global_center, axis=1)

    newly_picked: list[int] = []

    def _add_candidate(cand: int) -> bool:
        if cand not in picked_positions:
            picked_positions.add(cand)
            newly_picked.append(cand)
            return True
        return False

    if mode == "cluster_centers":
        per_cluster_sorted: dict[int, list[int]] = {}
        for cid in unique_clusters:
            c_pos = np.flatnonzero(labels == cid)
            c_order = c_pos[np.argsort(dists_to_own[c_pos], kind="mergesort")]
            per_cluster_sorted[cid] = [int(x) for x in c_order.tolist()]

        round_idx = 0
        while len(newly_picked) < target_k:
            added_in_round = 0
            for cid in unique_clusters:
                seq = per_cluster_sorted.get(cid, [])
                if round_idx < len(seq):
                    if _add_candidate(seq[round_idx]):
                        added_in_round += 1
                        if len(newly_picked) == target_k:
                            break
            if added_in_round == 0:
                break
            round_idx += 1

        if len(newly_picked) < target_k:
            fallback_order = np.argsort(dists_to_own, kind="mergesort")
            added_fb = pick_from_pool_fn(
                fallback_order, target_k - len(newly_picked), rng, picked_positions
            )
            newly_picked.extend(added_fb)

        return sorted(newly_picked)

    noise_pos = np.flatnonzero(labels < 0)
    if len(noise_pos) > 0:
        noise_sorted = noise_pos[np.argsort(-dists_to_own[noise_pos], kind="mergesort")]
        added_noise = pick_from_pool_fn(noise_sorted, target_k, rng, picked_positions)
        newly_picked.extend(added_noise)

    if len(newly_picked) < target_k:
        farthest_order = np.argsort(-dists_to_own, kind="mergesort")
        added_far = pick_from_pool_fn(
            farthest_order, target_k - len(newly_picked), rng, picked_positions
        )
        newly_picked.extend(added_far)

    return sorted(newly_picked)
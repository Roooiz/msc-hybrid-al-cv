from __future__ import annotations

from typing import Literal, Mapping, Sequence

import numpy as np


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


def compute_classification_uncertainty(
    probs: np.ndarray,
    method: Literal["entropy", "least_confidence", "margin", "combined"] = "combined",
    entropy_weight: float = 0.5,
    margin_weight: float = 0.5,
    eps: float = 1e-12,
) -> np.ndarray:
    """Вычисляет неопределённость по вероятностям классов (нормированная энтропия, LC, margin, комбинация)."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D probabilities array, got shape {arr.shape}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)

    row_sums = np.sum(arr, axis=1, keepdims=True)
    num_classes = arr.shape[1]
    uniform = np.full_like(arr, 1.0 / float(num_classes))
    safe_probs = np.where(row_sums > eps, arr / np.maximum(row_sums, eps), uniform)
    p_safe = np.clip(safe_probs, eps, 1.0)

    denom = float(np.log(max(2, num_classes)))
    norm_entropy = -np.sum(safe_probs * np.log(p_safe), axis=1) / denom
    norm_entropy = np.clip(norm_entropy, 0.0, 1.0)

    max_prob = np.max(safe_probs, axis=1)
    least_conf = np.clip(1.0 - max_prob, 0.0, 1.0)

    if num_classes >= 2:
        sorted_probs = np.sort(safe_probs, axis=1)
        top1 = sorted_probs[:, -1]
        top2 = sorted_probs[:, -2]
        margin_score = np.clip(1.0 - np.clip(top1 - top2, 0.0, 1.0), 0.0, 1.0)
    else:
        margin_score = least_conf.copy()

    mode = method.lower().strip()
    if mode == "entropy":
        scores = norm_entropy
    elif mode == "least_confidence":
        scores = least_conf
    elif mode == "margin":
        scores = margin_score
    elif mode == "combined":
        w_sum = float(entropy_weight) + float(margin_weight)
        if w_sum <= 0.0:
            raise ValueError("Sum of entropy_weight and margin_weight must be positive.")
        w_ent = float(entropy_weight) / w_sum
        w_mar = float(margin_weight) / w_sum
        scores = np.clip(w_ent * norm_entropy + w_mar * margin_score, 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported classification uncertainty method '{method}'.")

    return np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32, copy=False)


def _normalize_01_safe(values: np.ndarray) -> np.ndarray:
    """Нормализует вектор к [0, 1] с защитой от NaN, inf и вырожденного диапазона."""
    cleaned = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if cleaned.size == 0:
        return cleaned.astype(np.float32, copy=False)
    vmin = float(np.min(cleaned))
    vmax = float(np.max(cleaned))
    span = vmax - vmin
    if not np.isfinite(span) or span <= 1e-12:
        return np.zeros_like(cleaned, dtype=np.float32)
    normed = (cleaned - vmin) / span
    return np.clip(normed, 0.0, 1.0).astype(np.float32, copy=False)


def compute_yolo_segmentation_uncertainty(
    masks_probs: Sequence[np.ndarray] | np.ndarray,
    box_confs: Sequence[np.ndarray | float] | None = None,
    mask_weight: float = 0.7,
    box_weight: float = 0.3,
    eps: float = 1e-6,
) -> np.ndarray:
    """Вычисляет неопределённость сегментации YOLO по бинарной энтропии masks.data и 1 - mean(boxes.conf)."""
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError(f"eps must be in (0.0, 0.5), got {eps}.")

    n_items = len(masks_probs)
    if n_items == 0:
        raise ValueError("masks_probs must not be empty.")

    if box_confs is not None and len(box_confs) != n_items:
        raise ValueError(
            f"Length mismatch: got {len(box_confs)} box_confs for {n_items} masks_probs."
        )

    mask_entropies = np.zeros(n_items, dtype=np.float64)
    box_uncertainties = np.zeros(n_items, dtype=np.float64)

    for idx in range(n_items):
        raw_mask = np.asarray(masks_probs[idx], dtype=np.float64)
        if raw_mask.size == 0:
            mask_entropies[idx] = 0.0
        else:
            cleaned_mask = np.nan_to_num(raw_mask, nan=0.5, posinf=1.0, neginf=0.0)
            p = np.clip(cleaned_mask, eps, 1.0 - eps)
            bce = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)
            mean_bce = float(np.mean(bce))
            mask_entropies[idx] = mean_bce if np.isfinite(mean_bce) else 0.0

        if box_confs is not None:
            raw_conf = np.asarray(box_confs[idx], dtype=np.float64).ravel()
            valid_conf = raw_conf[np.isfinite(raw_conf)]
            if valid_conf.size == 0:
                box_uncertainties[idx] = 1.0
            else:
                clipped_conf = np.clip(valid_conf, 0.0, 1.0)
                box_uncertainties[idx] = float(np.clip(1.0 - np.mean(clipped_conf), 0.0, 1.0))

    norm_mask = _normalize_01_safe(mask_entropies).astype(np.float64)

    if box_confs is None:
        return norm_mask.astype(np.float32, copy=False)

    norm_box = _normalize_01_safe(box_uncertainties).astype(np.float64)
    w_sum = float(mask_weight) + float(box_weight)
    if w_sum <= 0.0:
        raise ValueError("Sum of mask_weight and box_weight must be positive.")

    w_m = float(mask_weight) / w_sum
    w_b = float(box_weight) / w_sum
    combined = np.clip(w_m * norm_mask + w_b * norm_box, 0.0, 1.0)
    return np.nan_to_num(combined, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32, copy=False)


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

    # Поддерживаем минимальное расстояние до уже выбранного множества для каждого объекта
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


def select_datamix_quotas(
    total_k: int,
    easy_ratio: float,
    error_ratio: float,
    uncertain_ratio: float,
    classes: Sequence[str] | None = None,
) -> dict[str, int] | dict[str, dict[str, int]]:
    """Рассчитывает квоты по корзинам easy/error/uncertain (и стратам классов при необходимости)."""
    k = max(0, int(total_k))
    bucket_names = ("easy", "error", "uncertain")
    bucket_counts_list = _allocate_counts_with_remainders(
        k, [float(easy_ratio), float(error_ratio), float(uncertain_ratio)]
    )
    bucket_quotas = {name: count for name, count in zip(bucket_names, bucket_counts_list)}

    if classes is None:
        return bucket_quotas

    class_list = [str(c) for c in classes]
    if len(class_list) == 0:
        return bucket_quotas

    unique_classes: list[str] = []
    seen_cls: set[str] = set()
    for c in class_list:
        if c not in seen_cls:
            seen_cls.add(c)
            unique_classes.append(c)

    cls_counts = np.array(
        [sum(1 for item in class_list if item == c) for c in unique_classes],
        dtype=np.float64,
    )
    cls_weights = cls_counts / max(1.0, float(np.sum(cls_counts)))

    per_bucket_per_class: dict[str, dict[str, int]] = {}
    for b_name, b_total in bucket_quotas.items():
        alloc = _allocate_counts_with_remainders(b_total, cls_weights.tolist())
        per_bucket_per_class[b_name] = {
            c_name: int(c_alloc) for c_name, c_alloc in zip(unique_classes, alloc)
        }

    return per_bucket_per_class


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
) -> np.ndarray:
    """Единая точка входа отбора row_id из пула по выбранной стратегии активного обучения."""
    ids_arr = np.asarray(pool_row_ids, dtype=np.int64).ravel()
    n_pool = int(len(ids_arr))
    target_k = resolve_budget(n_pool, budget)
    if target_k == 0:
        return np.empty(0, dtype=np.int64)

    rng = np.random.default_rng(seed)
    strat = strategy.lower().strip()
    all_positions = np.arange(n_pool, dtype=np.int64)
    picked_positions: set[int] = set()

    if strat == "random":
        chosen_pos = rng.choice(all_positions, size=target_k, replace=False)
        return ids_arr[np.asarray(chosen_pos, dtype=np.int64)]

    if strat == "uncertainty":
        if uncertainty_scores is None:
            raise ValueError("uncertainty_scores is required when strategy='uncertainty'.")
        scores = np.asarray(uncertainty_scores, dtype=np.float64).ravel()
        if len(scores) != n_pool:
            raise ValueError(
                f"uncertainty_scores length ({len(scores)}) != pool size ({n_pool})."
            )
        safe_scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        order = np.argsort(-safe_scores, kind="mergesort")
        top_pos = order[:target_k]
        return ids_arr[top_pos]

    if strat == "diversity_fps":
        if features is None:
            raise ValueError("features is required when strategy='diversity_fps'.")
        feats = np.asarray(features, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[0] != n_pool:
            raise ValueError(
                f"features shape {feats.shape} does not match pool size {n_pool}."
            )
        fps_pos = farthest_point_sampling(feats, k=target_k, seed=seed)
        return ids_arr[fps_pos]

    if strat in {"cluster_centers", "outliers"}:
        if features is None or cluster_labels is None:
            raise ValueError(
                f"features and cluster_labels are required when strategy='{strat}'."
            )
        feats = np.asarray(features, dtype=np.float64)
        labels = np.asarray(cluster_labels, dtype=np.int64).ravel()
        if feats.ndim != 2 or feats.shape[0] != n_pool or len(labels) != n_pool:
            raise ValueError("Invalid dimensions for features or cluster_labels.")

        unique_clusters = sorted(int(c) for c in np.unique(labels) if int(c) >= 0)
        centroids_list: list[np.ndarray] = []
        for cid in unique_clusters:
            c_feats = feats[labels == cid]
            centroids_list.append(np.mean(c_feats, axis=0))

        if len(centroids_list) > 0:
            centroids_arr = np.vstack(centroids_list)
            dists_to_own = np.zeros(n_pool, dtype=np.float64)
            c_to_pos = {cid: i for i, cid in enumerate(unique_clusters)}
            for pos in range(n_pool):
                cid = int(labels[pos])
                if cid in c_to_pos:
                    dists_to_own[pos] = float(np.linalg.norm(feats[pos] - centroids_arr[c_to_pos[cid]]))
                else:
                    global_center = np.mean(feats, axis=0)
                    dists_to_own[pos] = float(np.linalg.norm(feats[pos] - global_center))
        else:
            global_center = np.mean(feats, axis=0)
            dists_to_own = np.linalg.norm(feats - global_center, axis=1)

        if strat == "cluster_centers":
            # По раундам берём ближайший к центроиду элемент из каждого кластера
            per_cluster_sorted: dict[int, list[int]] = {}
            for cid in unique_clusters:
                c_pos = np.flatnonzero(labels == cid)
                c_order = c_pos[np.argsort(dists_to_own[c_pos], kind="mergesort")]
                per_cluster_sorted[cid] = [int(x) for x in c_order.tolist()]

            round_idx = 0
            while len(picked_positions) < target_k:
                added_in_round = 0
                for cid in unique_clusters:
                    seq = per_cluster_sorted.get(cid, [])
                    if round_idx < len(seq):
                        cand = seq[round_idx]
                        if cand not in picked_positions:
                            picked_positions.add(cand)
                            added_in_round += 1
                            if len(picked_positions) == target_k:
                                break
                if added_in_round == 0:
                    break
                round_idx += 1

            if len(picked_positions) < target_k:
                fallback_order = np.argsort(dists_to_own, kind="mergesort")
                _pick_from_pool(fallback_order, target_k - len(picked_positions), rng, picked_positions)

            return ids_arr[np.asarray(sorted(picked_positions), dtype=np.int64)]

        # strat == "outliers": сначала аутлайеры шума (label < 0), затем наиболее удалённые от центроидов
        noise_pos = np.flatnonzero(labels < 0)
        if len(noise_pos) > 0:
            noise_sorted = noise_pos[np.argsort(-dists_to_own[noise_pos], kind="mergesort")]
            _pick_from_pool(noise_sorted, target_k, rng, picked_positions)

        if len(picked_positions) < target_k:
            farthest_order = np.argsort(-dists_to_own, kind="mergesort")
            _pick_from_pool(farthest_order, target_k - len(picked_positions), rng, picked_positions)

        return ids_arr[np.asarray(sorted(picked_positions), dtype=np.int64)]

    if strat == "datamix":
        if buckets is None:
            raise ValueError("buckets mapping ('easy', 'error', 'uncertain') is required for strategy='datamix'.")

        q_map = quotas or {"easy": 0.2, "error": 0.4, "uncertain": 0.4}
        easy_r = float(q_map.get("easy", 0.2))
        error_r = float(q_map.get("error", 0.4))
        unc_r = float(q_map.get("uncertain", 0.4))

        bucket_quotas = select_datamix_quotas(
            total_k=target_k,
            easy_ratio=easy_r,
            error_ratio=error_r,
            uncertain_ratio=unc_r,
            classes=None,
        )
        assert isinstance(bucket_quotas, dict)

        for b_name in ("easy", "error", "uncertain"):
            b_quota = int(bucket_quotas.get(b_name, 0))
            if b_quota <= 0:
                continue
            raw_b_ids = buckets.get(b_name)
            if raw_b_ids is None or len(raw_b_ids) == 0:
                continue

            b_id_set = {int(x) for x in np.asarray(raw_b_ids, dtype=np.int64).ravel().tolist()}
            b_pos = np.asarray(
                [idx for idx, rid in enumerate(ids_arr.tolist()) if int(rid) in b_id_set],
                dtype=np.int64,
            )
            if len(b_pos) == 0:
                continue

            if classes is not None and len(classes) == n_pool:
                cls_arr = np.asarray([str(c) for c in classes], dtype=object)
                b_classes = cls_arr[b_pos]
                unique_b_cls = sorted(set(b_classes.tolist()))
                c_weights = [
                    float(np.sum(b_classes == c)) / float(len(b_classes))
                    for c in unique_b_cls
                ]
                per_cls_alloc = _allocate_counts_with_remainders(b_quota, c_weights)
                for c_name, c_take in zip(unique_b_cls, per_cls_alloc):
                    sub_pos = b_pos[b_classes == c_name]
                    _pick_from_pool(sub_pos, c_take, rng, picked_positions)

            still_needed = b_quota - sum(
                1 for p in picked_positions if int(ids_arr[p]) in b_id_set
            )
            if still_needed > 0:
                _pick_from_pool(b_pos, still_needed, rng, picked_positions)

        if len(picked_positions) < target_k:
            if uncertainty_scores is not None and len(uncertainty_scores) == n_pool:
                scores = np.nan_to_num(
                    np.asarray(uncertainty_scores, dtype=np.float64).ravel(),
                    nan=-np.inf,
                )
                fallback_order = np.argsort(-scores, kind="mergesort")
            else:
                fallback_order = all_positions
            _pick_from_pool(fallback_order, target_k - len(picked_positions), rng, picked_positions)

        return ids_arr[np.asarray(sorted(picked_positions), dtype=np.int64)]

    raise ValueError(f"Unsupported selection strategy '{strategy}'.")
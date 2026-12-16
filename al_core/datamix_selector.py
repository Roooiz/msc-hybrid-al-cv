from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from al_core.diversity_selector import l2_normalize_rows_f64, pick_diverse_from_ranked_positions
from al_core.uncertainty_selector import compute_classification_uncertainty

AllocateCountsFn = Callable[[int, Sequence[float]], list[int]]
PickFromPoolFn = Callable[[np.ndarray, int, np.random.Generator, set[int]], list[int]]


def select_datamix_quotas(
    total_k: int,
    easy_ratio: float,
    error_ratio: float,
    uncertain_ratio: float,
    allocate_counts_fn: AllocateCountsFn,
    classes: Sequence[str] | None = None,
) -> dict[str, int] | dict[str, dict[str, int]]:
    """Рассчитывает квоты по корзинам easy/error/uncertain (и стратам классов при необходимости)."""
    k = max(0, int(total_k))
    bucket_names = ("easy", "error", "uncertain")
    bucket_counts_list = allocate_counts_fn(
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
        alloc = allocate_counts_fn(b_total, cls_weights.tolist())
        per_bucket_per_class[b_name] = {
            c_name: int(c_alloc) for c_name, c_alloc in zip(unique_classes, alloc)
        }

    return per_bucket_per_class


def build_buckets_from_predictions(
    n_pool: int,
    probs: np.ndarray,
    true_labels: Sequence[str | int],
    class_names: Sequence[str],
    unc_scores: np.ndarray,
    easy_quantile: float,
) -> dict[str, np.ndarray]:
    """Строит непересекающиеся корзины easy/error/uncertain по вероятностям, меткам и неопределённости."""
    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim != 2 or p_arr.shape[0] != n_pool:
        raise ValueError(f"probs shape {p_arr.shape} does not match pool size {n_pool}.")
    if len(true_labels) != n_pool:
        raise ValueError(f"true_labels length ({len(true_labels)}) != pool size ({n_pool}).")

    unc_arr = np.asarray(unc_scores, dtype=np.float64).ravel()
    if len(unc_arr) != n_pool:
        raise ValueError(f"unc_scores length ({len(unc_arr)}) != pool size ({n_pool}).")

    cls_list = [str(c) for c in class_names]
    idx_to_cls = {i: name for i, name in enumerate(cls_list)}
    pred_idx = np.argmax(p_arr, axis=1)
    prob_pred = p_arr[np.arange(n_pool), pred_idx]
    pred_strs = [idx_to_cls.get(int(i), "") for i in pred_idx.tolist()]
    gold_strs = [str(g) for g in true_labels]
    is_correct = np.asarray([g == p for g, p in zip(gold_strs, pred_strs)], dtype=bool)

    q_val = float(np.clip(easy_quantile, 0.0, 1.0))
    if np.any(is_correct) and q_val > 0.0:
        thr = float(np.quantile(prob_pred[is_correct], 1.0 - q_val))
        easy_mask = is_correct & (prob_pred >= thr)
    else:
        easy_mask = np.zeros(n_pool, dtype=bool)

    remaining_mask = ~easy_mask
    if np.any(remaining_mask):
        unc_thr = float(np.median(unc_arr[remaining_mask]))
        unc_mask = remaining_mask & (unc_arr >= unc_thr)
    else:
        unc_mask = np.zeros(n_pool, dtype=bool)

    error_mask = remaining_mask & (~unc_mask)

    all_pos = np.arange(n_pool, dtype=np.int64)
    easy_pos = all_pos[easy_mask]
    easy_pos = easy_pos[np.argsort(-prob_pred[easy_pos], kind="mergesort")]

    error_pos = all_pos[error_mask]
    error_pos = error_pos[np.argsort(-prob_pred[error_pos], kind="mergesort")]

    unc_pos = all_pos[unc_mask]
    unc_pos = unc_pos[np.argsort(-unc_arr[unc_pos], kind="mergesort")]

    return {
        "easy": easy_pos,
        "error": error_pos,
        "uncertain": unc_pos,
    }


def select_datamix_positions(
    ids_arr: np.ndarray,
    target_k: int,
    rng: np.random.Generator,
    picked_positions: set[int],
    allocate_counts_fn: AllocateCountsFn,
    pick_from_pool_fn: PickFromPoolFn,
    features: np.ndarray | None = None,
    uncertainty_scores: np.ndarray | None = None,
    buckets: Mapping[str, np.ndarray] | None = None,
    classes: Sequence[str] | None = None,
    quotas: Mapping[str, float] | None = None,
    diversity_in_buckets: bool = False,
    pool_multiplier: int = 4,
    stratify_by_class: bool = True,
    probs: np.ndarray | None = None,
    true_labels: Sequence[str | int] | None = None,
    class_names: Sequence[str] | None = None,
    easy_quantile: float = 0.25,
    diversity_buckets: Sequence[str] = ("uncertain", "error", "easy"),
) -> np.ndarray | None:
    """Отбирает позиции в пуле по квотам DataMix (опционально с diversity внутри корзин)."""
    n_pool = int(len(ids_arr))
    safe_unc: np.ndarray | None = None
    if uncertainty_scores is not None and len(uncertainty_scores) == n_pool:
        safe_unc = np.nan_to_num(
            np.asarray(uncertainty_scores, dtype=np.float64).ravel(),
            nan=-np.inf,
        )
    elif probs is not None:
        safe_unc = compute_classification_uncertainty(probs).astype(np.float64)

    resolved_buckets: Mapping[str, np.ndarray] | None = buckets
    if resolved_buckets is None:
        if probs is not None and true_labels is not None and class_names is not None:
            unc_for_build = (
                safe_unc
                if safe_unc is not None
                else compute_classification_uncertainty(probs).astype(np.float64)
            )
            resolved_buckets = build_buckets_from_predictions(
                n_pool=n_pool,
                probs=probs,
                true_labels=true_labels,
                class_names=class_names,
                unc_scores=unc_for_build,
                easy_quantile=easy_quantile,
            )
        else:
            raise ValueError(
                "Provide either 'buckets' or ('probs', 'true_labels', 'class_names') for strategy='datamix'."
            )

    feats_norm: np.ndarray | None = None
    if diversity_in_buckets:
        if features is None:
            raise ValueError("features is required when diversity_in_buckets=True.")
        feats_arr = np.asarray(features, dtype=np.float64)
        if feats_arr.ndim != 2 or feats_arr.shape[0] != n_pool:
            raise ValueError(
                f"features shape {feats_arr.shape} does not match pool size {n_pool}."
            )
        feats_norm = l2_normalize_rows_f64(feats_arr)

    q_map = quotas or {"easy": 0.2, "error": 0.4, "uncertain": 0.4}
    bucket_quotas = select_datamix_quotas(
        total_k=target_k,
        easy_ratio=float(q_map.get("easy", 0.2)),
        error_ratio=float(q_map.get("error", 0.4)),
        uncertain_ratio=float(q_map.get("uncertain", 0.4)),
        allocate_counts_fn=allocate_counts_fn,
        classes=None,
    )
    assert isinstance(bucket_quotas, dict)

    id_to_pos = {int(rid): int(pos) for pos, rid in enumerate(ids_arr.tolist())}
    div_set = {str(b).strip() for b in diversity_buckets}
    cls_arr = (
        np.asarray([str(c) for c in classes], dtype=object)
        if classes is not None and len(classes) == n_pool
        else None
    )

    for b_name in ("uncertain", "error", "easy"):
        b_quota = int(bucket_quotas.get(b_name, 0))
        if b_quota <= 0:
            continue
        raw_b_vals = resolved_buckets.get(b_name)
        if raw_b_vals is None or len(raw_b_vals) == 0:
            continue

        b_vals_arr = np.asarray(raw_b_vals, dtype=np.int64).ravel()
        b_pos_list: list[int] = []
        seen_b_pos: set[int] = set()
        for v in b_vals_arr.tolist():
            vi = int(v)
            if vi in id_to_pos:
                pos = id_to_pos[vi]
            elif 0 <= vi < n_pool:
                pos = vi
            else:
                continue
            if pos not in seen_b_pos:
                seen_b_pos.add(pos)
                b_pos_list.append(pos)

        if not b_pos_list:
            continue
        b_pos = np.asarray(b_pos_list, dtype=np.int64)
        b_pos_set = set(b_pos_list)
        use_div = bool(diversity_in_buckets and feats_norm is not None and b_name in div_set)

        if stratify_by_class and cls_arr is not None:
            b_classes = cls_arr[b_pos]
            unique_b_cls = sorted(set(b_classes.tolist()))
            c_weights = [
                float(np.sum(b_classes == c)) / float(len(b_classes))
                for c in unique_b_cls
            ]
            per_cls_alloc = allocate_counts_fn(b_quota, c_weights)
            for c_name, c_take in zip(unique_b_cls, per_cls_alloc):
                if c_take <= 0:
                    continue
                sub_pos = [int(p) for p, c in zip(b_pos.tolist(), b_classes.tolist()) if c == c_name]
                if use_div and feats_norm is not None:
                    got = pick_diverse_from_ranked_positions(
                        ranked_positions=sub_pos,
                        feats_norm=feats_norm,
                        k=c_take,
                        pool_multiplier=pool_multiplier,
                        already_picked=picked_positions,
                    )
                    picked_positions.update(got)
                else:
                    pick_from_pool_fn(
                        np.asarray(sub_pos, dtype=np.int64),
                        c_take,
                        rng,
                        picked_positions,
                    )

        still_needed = b_quota - sum(1 for p in picked_positions if p in b_pos_set)
        if still_needed > 0:
            if use_div and feats_norm is not None:
                got = pick_diverse_from_ranked_positions(
                    ranked_positions=b_pos_list,
                    feats_norm=feats_norm,
                    k=still_needed,
                    pool_multiplier=pool_multiplier,
                    already_picked=picked_positions,
                )
                picked_positions.update(got)
            else:
                pick_from_pool_fn(b_pos, still_needed, rng, picked_positions)

    return safe_unc
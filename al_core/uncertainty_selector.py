from __future__ import annotations

from typing import Literal, Sequence

import numpy as np


def select_uncertainty_positions(
    uncertainty_scores: np.ndarray,
    n_pool: int,
    target_k: int,
) -> np.ndarray:
    """Возвращает позиции топ-target_k объектов по убыванию uncertainty_scores."""
    scores = np.asarray(uncertainty_scores, dtype=np.float64).ravel()
    if len(scores) != n_pool:
        raise ValueError(
            f"uncertainty_scores length ({len(scores)}) != pool size ({n_pool})."
        )
    safe_scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    order = np.argsort(-safe_scores, kind="mergesort")
    return order[:target_k]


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
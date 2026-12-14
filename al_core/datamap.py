from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EpochDynamicsRecord:
    """Одна запись истории обучения объекта на конкретной эпохе."""

    row_id: int
    epoch: int
    gold: str | int
    logits: list[float]
    probs: list[float] | None = None


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Вычисляет численно устойчивый softmax по строкам матрицы логитов."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        shifted = arr - np.max(arr)
        exp_vals = np.exp(shifted)
        total = float(np.sum(exp_vals))
        if total <= 0.0 or not np.isfinite(total):
            return np.full_like(arr, 1.0 / max(1, arr.shape[0]))
        return exp_vals / total

    shifted_2d = arr - np.max(arr, axis=1, keepdims=True)
    exp_2d = np.exp(shifted_2d)
    row_sums = np.sum(exp_2d, axis=1, keepdims=True)
    uniform = np.full_like(arr, 1.0 / max(1, arr.shape[1]))
    safe_probs = np.where(
        np.isfinite(row_sums) & (row_sums > 0.0),
        exp_2d / np.maximum(row_sums, 1e-12),
        uniform,
    )
    return np.clip(safe_probs, 0.0, 1.0)


def _resolve_gold_index_and_pred_index(
    gold_val: Any,
    num_classes: int,
    class_to_idx: dict[str, int],
    probs_row: np.ndarray,
) -> tuple[int | None, int]:
    """Определяет индекс золотого класса и индекс предсказанного класса по вектору вероятностей."""
    pred_idx = int(np.argmax(probs_row))
    if num_classes <= 0:
        return None, pred_idx

    if isinstance(gold_val, (int, np.integer)) and not isinstance(gold_val, bool):
        g_int = int(gold_val)
        if 0 <= g_int < num_classes:
            return g_int, pred_idx
        return None, pred_idx

    gold_str = str(gold_val).strip()
    if gold_str.isdigit():
        g_int = int(gold_str)
        if 0 <= g_int < num_classes:
            return g_int, pred_idx

    if gold_str in class_to_idx:
        return int(class_to_idx[gold_str]), pred_idx

    return None, pred_idx


def load_dynamics_jsonl(paths: Sequence[Path | str]) -> pd.DataFrame:
    """Читает файлы dynamics_epoch_{e}.jsonl и формирует таблицу динамики по (row_id, epoch)."""
    file_paths = [Path(p) for p in paths]
    if len(file_paths) == 0:
        raise ValueError("paths must not be empty when loading dynamics JSONL files.")

    raw_rows: list[dict[str, Any]] = []
    label_tokens: list[str] = []

    for fpath in file_paths:
        if not fpath.exists():
            raise FileNotFoundError(f"Dynamics file not found: {fpath}")
        with fpath.open("r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                if "row_id" not in payload or "gold" not in payload:
                    raise ValueError(
                        f"Missing 'row_id' or 'gold' in {fpath} at line {line_num}."
                    )

                raw_logits = payload.get("logits")
                raw_probs = payload.get("probs")
                if raw_logits is None and raw_probs is None:
                    raise ValueError(
                        f"Record in {fpath} line {line_num} must provide 'logits' or 'probs'."
                    )

                gold_val = payload["gold"]
                if not (isinstance(gold_val, (int, np.integer)) and not isinstance(gold_val, bool)):
                    gold_str = str(gold_val).strip()
                    if not gold_str.isdigit() and gold_str not in label_tokens:
                        label_tokens.append(gold_str)

                raw_rows.append(
                    {
                        "row_id": int(payload["row_id"]),
                        "epoch": int(payload.get("epoch", 0)),
                        "gold": gold_val,
                        "logits": list(raw_logits) if raw_logits is not None else None,
                        "probs": list(raw_probs) if raw_probs is not None else None,
                    }
                )

    if len(raw_rows) == 0:
        return pd.DataFrame(
            columns=[
                "row_id",
                "epoch",
                "gold",
                "gold_prob",
                "is_correct",
                "pred_idx",
            ]
        )

    class_to_idx: dict[str, int] = {tok: idx for idx, tok in enumerate(sorted(label_tokens))}
    records: list[dict[str, Any]] = []

    for item in raw_rows:
        if item["probs"] is not None:
            p_arr = np.asarray(item["probs"], dtype=np.float64)
            p_arr = np.nan_to_num(p_arr, nan=0.0, posinf=0.0, neginf=0.0)
            p_arr = np.clip(p_arr, 0.0, 1.0)
            p_sum = float(np.sum(p_arr))
            if p_sum > 1e-12:
                probs_vec = p_arr / p_sum
            else:
                probs_vec = np.full(max(1, p_arr.shape[0]), 1.0 / max(1, p_arr.shape[0]))
        else:
            l_arr = np.asarray(item["logits"], dtype=np.float64)
            l_arr = np.nan_to_num(l_arr, nan=-1e9, posinf=1e9, neginf=-1e9)
            probs_vec = _softmax_rows(l_arr)

        num_classes = int(probs_vec.shape[0])
        gold_idx, pred_idx = _resolve_gold_index_and_pred_index(
            gold_val=item["gold"],
            num_classes=num_classes,
            class_to_idx=class_to_idx,
            probs_row=probs_vec,
        )

        if gold_idx is not None:
            gold_prob = float(probs_vec[gold_idx])
            is_correct = float(pred_idx == gold_idx)
        else:
            gold_prob = float(probs_vec[pred_idx]) if num_classes > 0 else 0.0
            is_correct = 0.0

        records.append(
            {
                "row_id": int(item["row_id"]),
                "epoch": int(item["epoch"]),
                "gold": str(item["gold"]),
                "gold_prob": float(np.clip(gold_prob, 0.0, 1.0)),
                "is_correct": float(is_correct),
                "pred_idx": int(pred_idx),
            }
        )

    df = pd.DataFrame(records)
    df = df.sort_values(["row_id", "epoch"], kind="mergesort").reset_index(drop=True)
    return df


def compute_datamap(
    dynamics_df: pd.DataFrame,
    easy_threshold: tuple[float, float] = (0.7, 0.25),
    ambiguous_sigma_min: float = 0.25,
) -> pd.DataFrame:
    """Вычисляет confidence_mu, variability_sigma (ddof=1), correctness и region для DataMap."""
    required = {"row_id", "gold", "gold_prob", "is_correct"}
    missing = [col for col in required if col not in dynamics_df.columns]
    if missing:
        raise ValueError(f"dynamics_df is missing required columns: {missing}")

    if len(dynamics_df) == 0:
        return pd.DataFrame(
            columns=[
                "row_id",
                "gt_class",
                "n_epochs",
                "confidence_mu",
                "variability_sigma",
                "correctness",
                "region",
            ]
        )

    easy_conf_min, easy_sigma_max = float(easy_threshold[0]), float(easy_threshold[1])
    amb_sigma_thr = float(ambiguous_sigma_min)

    grouped_rows: list[dict[str, Any]] = []
    for row_id, grp in dynamics_df.groupby("row_id", sort=True):
        probs_arr = grp["gold_prob"].to_numpy(dtype=np.float64)
        corr_arr = grp["is_correct"].to_numpy(dtype=np.float64)
        n_ep = int(len(probs_arr))

        conf_mu = float(np.mean(probs_arr))
        if n_ep >= 2:
            var_sigma = float(np.std(probs_arr, ddof=1))
        else:
            var_sigma = 0.0

        correctness = float(np.mean(corr_arr))
        gold_label = str(grp["gold"].iloc[-1])

        if conf_mu >= easy_conf_min and var_sigma <= easy_sigma_max:
            region = "easy_to_learn"
        elif var_sigma >= amb_sigma_thr:
            region = "ambiguous"
        else:
            region = "hard_to_learn"

        grouped_rows.append(
            {
                "row_id": int(row_id),
                "gt_class": gold_label,
                "n_epochs": n_ep,
                "confidence_mu": float(np.clip(conf_mu, 0.0, 1.0)),
                "variability_sigma": float(max(0.0, var_sigma)),
                "correctness": float(np.clip(correctness, 0.0, 1.0)),
                "region": region,
            }
        )

    result_df = pd.DataFrame(grouped_rows)
    result_df = result_df.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    return result_df
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

UNLABELED_TOKEN = "unlabeled"
REQUIRED_MANIFEST_COLUMNS = ("row_id", "split", "gt_class")


def _utc_now_iso() -> str:
    """Возвращает текущую метку времени в формате ISO-8601 в часовом поясе UTC."""
    return datetime.now(timezone.utc).isoformat()


def _compute_df_sha256(df: pd.DataFrame) -> str:
    """Вычисляет SHA-256 хэш DataFrame по его сериализации в CSV (UTF-8)."""
    serialized = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _is_labeled_value(value: Any) -> bool:
    """Проверяет, является ли значение метки валидной размеченной строкой (не пустой и не unlabeled)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    text = str(value).strip()
    return text != "" and text.lower() != UNLABELED_TOKEN


def _normalize_label(value: Any) -> str:
    """Нормализует метку класса: пустые значения и 'unlabeled' приводит к UNLABELED_TOKEN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return UNLABELED_TOKEN
    text = str(value).strip()
    if text == "" or text.lower() == UNLABELED_TOKEN:
        return UNLABELED_TOKEN
    return text


@dataclass(frozen=True)
class DatasetSnapshot:
    """Неизменяемое описание снапшота состояния датасета в истории изменений."""

    snapshot_id: str
    parent_snapshot_id: str | None
    created_at: str
    action: str
    seed: int | None
    pool_mode: str
    long_tail_mu: float | None
    n_total: int
    n_labeled: int
    n_unlabeled: int
    added_row_ids: list[int]
    changed_row_ids: list[int]
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Преобразует снапшот в обычный словарь для сериализации в JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DatasetSnapshot:
        """Восстанавливает экземпляр DatasetSnapshot из словаря метаданных."""
        return cls(
            snapshot_id=str(payload["snapshot_id"]),
            parent_snapshot_id=payload.get("parent_snapshot_id"),
            created_at=str(payload["created_at"]),
            action=str(payload["action"]),
            seed=int(payload["seed"]) if payload.get("seed") is not None else None,
            pool_mode=str(payload.get("pool_mode", "standard")),
            long_tail_mu=(
                float(payload["long_tail_mu"])
                if payload.get("long_tail_mu") is not None
                else None
            ),
            n_total=int(payload["n_total"]),
            n_labeled=int(payload["n_labeled"]),
            n_unlabeled=int(payload["n_unlabeled"]),
            added_row_ids=[int(x) for x in payload.get("added_row_ids", [])],
            changed_row_ids=[int(x) for x in payload.get("changed_row_ids", [])],
            manifest_sha256=str(payload["manifest_sha256"]),
        )


class HistoryManager:
    """Управляет версионированием манифеста датасета через иммутабельные снапшоты и журнал диффов."""

    def __init__(self, root_dir: Path | str) -> None:
        """Инициализирует хранилище снапшотов в указанной директории и создаёт индекс при отсутствии."""
        self.root_dir = Path(root_dir)
        self.snapshots_dir = self.root_dir / "snapshots"
        self.index_path = self.snapshots_dir / "history_index.json"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_index_exists()

    def _ensure_index_exists(self) -> None:
        """Создаёт пустой файл индекса снапшотов, если он ещё не существует."""
        if not self.index_path.exists():
            initial_index = {
                "active_snapshot_id": None,
                "snapshots": [],
            }
            self._write_json(self.index_path, initial_index)

    def _read_json(self, path: Path) -> dict[str, Any]:
        """Читает JSON-файл в кодировке UTF-8."""
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        """Записывает словарь в JSON-файл с отступами в кодировке UTF-8."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(dict(payload), fh, ensure_ascii=False, indent=2)

    def _load_index(self) -> dict[str, Any]:
        """Загружает актуальное состояние индекса снапшотов."""
        self._ensure_index_exists()
        return self._read_json(self.index_path)

    def _prepare_manifest(
        self,
        manifest_df: pd.DataFrame,
        pool_mode: str = "standard",
        long_tail_mu: float | None = None,
    ) -> pd.DataFrame:
        """Проверяет колонки и уникальность row_id, нормализует метки и сортирует манифест."""
        missing = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in manifest_df.columns]
        if missing:
            raise ValueError(f"Manifest is missing required columns: {missing}")

        df = manifest_df.copy()
        df["row_id"] = df["row_id"].astype(np.int64)
        if df["row_id"].duplicated().any():
            raise ValueError("Manifest contains duplicate row_id values.")

        df["split"] = df["split"].astype(str)
        df["gt_class"] = df["gt_class"].map(_normalize_label).astype(str)
        df["is_labeled"] = df["gt_class"].map(_is_labeled_value).astype(bool)

        if "pool_mode" not in df.columns:
            df["pool_mode"] = pool_mode
        else:
            df["pool_mode"] = df["pool_mode"].fillna(pool_mode).astype(str)

        if "long_tail_mu" not in df.columns:
            df["long_tail_mu"] = np.nan

        if long_tail_mu is not None:
            df["long_tail_mu"] = float(long_tail_mu)

        df = df.sort_values("row_id", kind="mergesort").reset_index(drop=True)
        return df

    def _next_snapshot_dir(self, seq: int, action: str, digest: str) -> tuple[str, Path]:
        """Формирует идентификатор снапшота и создаёт для него отдельный каталог."""
        snapshot_id = f"snap_{seq:04d}_{action}_{digest[:8]}"
        snap_dir = self.snapshots_dir / f"{seq:04d}_{snapshot_id}"
        snap_dir.mkdir(parents=True, exist_ok=False)
        return snapshot_id, snap_dir

    def _persist_snapshot(
        self,
        manifest_df: pd.DataFrame,
        action: str,
        parent_snapshot_id: str | None,
        seed: int | None,
        pool_mode: str,
        long_tail_mu: float | None,
        added_row_ids: Sequence[int],
        changed_row_ids: Sequence[int],
        diff_events: list[dict[str, Any]],
    ) -> DatasetSnapshot:
        """Сохраняет манифест, метаданные и журнал изменений снапшота, обновляя активный индекс."""
        index_data = self._load_index()
        seq = len(index_data["snapshots"]) + 1
        manifest_sha256 = _compute_df_sha256(manifest_df)
        snapshot_id, snap_dir = self._next_snapshot_dir(seq, action, manifest_sha256)

        n_total = int(len(manifest_df))
        n_labeled = int(manifest_df["is_labeled"].sum())
        n_unlabeled = int(n_total - n_labeled)

        snapshot = DatasetSnapshot(
            snapshot_id=snapshot_id,
            parent_snapshot_id=parent_snapshot_id,
            created_at=_utc_now_iso(),
            action=action,
            seed=seed,
            pool_mode=pool_mode,
            long_tail_mu=long_tail_mu,
            n_total=n_total,
            n_labeled=n_labeled,
            n_unlabeled=n_unlabeled,
            added_row_ids=sorted({int(x) for x in added_row_ids}),
            changed_row_ids=sorted({int(x) for x in changed_row_ids}),
            manifest_sha256=manifest_sha256,
        )

        manifest_df.to_csv(snap_dir / "manifest_snapshot.csv", index=False)
        self._write_json(snap_dir / "snapshot.json", snapshot.to_dict())

        diff_path = snap_dir / "diff_events.jsonl"
        with diff_path.open("w", encoding="utf-8") as fh:
            for event in diff_events:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

        index_data["snapshots"].append(
            {
                "seq": seq,
                "dir_name": snap_dir.name,
                "snapshot": snapshot.to_dict(),
            }
        )
        index_data["active_snapshot_id"] = snapshot_id
        self._write_json(self.index_path, index_data)

        return snapshot

    def init_from_manifest(
        self,
        manifest_df: pd.DataFrame,
        seed: int = 42,
        pool_mode: str = "standard",
        long_tail_mu: float | None = None,
    ) -> DatasetSnapshot:
        """Создаёт начальный снапшот датасета из переданного манифеста и делает его активным."""
        prepared = self._prepare_manifest(
            manifest_df=manifest_df,
            pool_mode=pool_mode,
            long_tail_mu=long_tail_mu,
        )
        index_data = self._load_index()
        parent_id = index_data.get("active_snapshot_id")
        all_ids = prepared["row_id"].tolist()

        diff_events = [
            {
                "row_id": int(row_id),
                "field": "init",
                "old_value": None,
                "new_value": {
                    "split": str(split),
                    "gt_class": str(gt_class),
                    "pool_mode": str(mode),
                },
            }
            for row_id, split, gt_class, mode in zip(
                prepared["row_id"],
                prepared["split"],
                prepared["gt_class"],
                prepared["pool_mode"],
            )
        ]

        return self._persist_snapshot(
            manifest_df=prepared,
            action="init_pool",
            parent_snapshot_id=parent_id,
            seed=seed,
            pool_mode=pool_mode,
            long_tail_mu=long_tail_mu,
            added_row_ids=all_ids,
            changed_row_ids=[],
            diff_events=diff_events,
        )

    def apply_long_tail(
        self,
        mu: float,
        seed: int = 42,
        min_per_class: int = 1,
    ) -> DatasetSnapshot:
        """Применяет экспоненциальное прореживание классов в train_pool (переводя отброшенные в unlabeled)."""
        if mu <= 0.0 or mu > 1.0:
            raise ValueError(f"long_tail parameter mu must be in (0, 1], got {mu}")
        if min_per_class < 0:
            raise ValueError(f"min_per_class must be non-negative, got {min_per_class}")

        parent_snap, current_df = self.load_active_snapshot()
        rng = np.random.default_rng(seed)

        updated_df = current_df.copy()
        pool_mask = (updated_df["split"] == "train_pool") & updated_df["is_labeled"]
        pool_df = updated_df.loc[pool_mask]

        diff_events: list[dict[str, Any]] = []
        changed_ids: list[int] = []

        if len(pool_df) > 0:
            classes = sorted(pool_df["gt_class"].unique().tolist())
            num_classes = max(1, len(classes))
            keep_row_ids: set[int] = set()

            for rank, cls_name in enumerate(classes):
                cls_rows = pool_df[pool_df["gt_class"] == cls_name]["row_id"].to_numpy(dtype=np.int64)
                n_cls = len(cls_rows)
                if n_cls == 0:
                    continue

                if num_classes == 1:
                    keep_prob = 1.0
                else:
                    exponent = rank / float(num_classes - 1)
                    keep_prob = float(np.clip(mu ** exponent, 0.0, 1.0))

                n_keep = int(np.floor(n_cls * keep_prob))
                n_keep = max(min(min_per_class, n_cls), n_keep)
                n_keep = min(n_cls, n_keep)

                if n_keep > 0:
                    chosen = rng.choice(cls_rows, size=n_keep, replace=False)
                    keep_row_ids.update(int(x) for x in chosen.tolist())

            drop_mask = pool_mask & (~updated_df["row_id"].isin(keep_row_ids))
            for idx, row in updated_df.loc[drop_mask].iterrows():
                old_class = str(row["gt_class"])
                updated_df.at[idx, "gt_class"] = UNLABELED_TOKEN
                updated_df.at[idx, "is_labeled"] = False
                row_id_int = int(row["row_id"])
                changed_ids.append(row_id_int)
                diff_events.append(
                    {
                        "row_id": row_id_int,
                        "field": "gt_class",
                        "old_value": old_class,
                        "new_value": UNLABELED_TOKEN,
                    }
                )

        updated_df["pool_mode"] = "long_tail"
        updated_df["long_tail_mu"] = float(mu)

        return self._persist_snapshot(
            manifest_df=updated_df,
            action="apply_long_tail",
            parent_snapshot_id=parent_snap.snapshot_id,
            seed=seed,
            pool_mode="long_tail",
            long_tail_mu=float(mu),
            added_row_ids=[],
            changed_row_ids=changed_ids,
            diff_events=diff_events,
        )

    def commit_labeled_batch(
        self,
        row_ids: Sequence[int],
        labels: Sequence[str] | Mapping[int, str] | None = None,
        action: str = "label_batch",
        seed: int | None = None,
    ) -> DatasetSnapshot:
        """Фиксирует разметку для переданных row_id в новом снапшоте и записывает диффы меток."""
        parent_snap, current_df = self.load_active_snapshot()
        target_ids = [int(x) for x in row_ids]
        if len(target_ids) == 0:
            raise ValueError("row_ids must not be empty when committing a labeled batch.")

        if isinstance(labels, Mapping):
            label_map = {int(k): _normalize_label(v) for k, v in labels.items()}
        elif labels is not None:
            label_list = list(labels)
            if len(label_list) != len(target_ids):
                raise ValueError(
                    f"Length mismatch: got {len(label_list)} labels for {len(target_ids)} row_ids."
                )
            label_map = {
                rid: _normalize_label(lbl)
                for rid, lbl in zip(target_ids, label_list)
            }
        else:
            label_map = {}

        updated_df = current_df.copy()
        id_to_index = {int(rid): int(idx) for idx, rid in enumerate(updated_df["row_id"])}

        diff_events: list[dict[str, Any]] = []
        changed_ids: list[int] = []

        for rid in target_ids:
            if rid not in id_to_index:
                raise KeyError(f"row_id {rid} not found in active manifest.")
            idx = id_to_index[rid]
            old_val = str(updated_df.at[idx, "gt_class"])

            if rid in label_map:
                new_val = label_map[rid]
            elif _is_labeled_value(old_val):
                new_val = old_val
            else:
                raise ValueError(
                    f"No label provided for currently unlabeled row_id={rid}."
                )

            new_labeled = _is_labeled_value(new_val)
            old_labeled = bool(updated_df.at[idx, "is_labeled"])

            if new_val != old_val or new_labeled != old_labeled:
                updated_df.at[idx, "gt_class"] = new_val
                updated_df.at[idx, "is_labeled"] = new_labeled
                changed_ids.append(rid)
                diff_events.append(
                    {
                        "row_id": rid,
                        "field": "gt_class",
                        "old_value": old_val,
                        "new_value": new_val,
                    }
                )

        return self._persist_snapshot(
            manifest_df=updated_df,
            action=action,
            parent_snapshot_id=parent_snap.snapshot_id,
            seed=seed,
            pool_mode=parent_snap.pool_mode,
            long_tail_mu=parent_snap.long_tail_mu,
            added_row_ids=[],
            changed_row_ids=changed_ids,
            diff_events=diff_events,
        )

    def load_snapshot(self, snapshot_id: str) -> tuple[DatasetSnapshot, pd.DataFrame]:
        """Загружает метаданные и таблицу манифеста для конкретного снапшота по snapshot_id."""
        index_data = self._load_index()
        for entry in index_data["snapshots"]:
            snap_obj = DatasetSnapshot.from_dict(entry["snapshot"])
            if snap_obj.snapshot_id == snapshot_id:
                snap_dir = self.snapshots_dir / str(entry["dir_name"])
                manifest_df = pd.read_csv(snap_dir / "manifest_snapshot.csv")
                manifest_df["row_id"] = manifest_df["row_id"].astype(np.int64)
                manifest_df["gt_class"] = manifest_df["gt_class"].map(_normalize_label).astype(str)
                manifest_df["is_labeled"] = manifest_df["is_labeled"].astype(bool)
                return snap_obj, manifest_df
        raise KeyError(f"Snapshot '{snapshot_id}' not found in {self.index_path}.")

    def load_active_snapshot(self) -> tuple[DatasetSnapshot, pd.DataFrame]:
        """Возвращает текущий активный снапшот и его манифест."""
        index_data = self._load_index()
        active_id = index_data.get("active_snapshot_id")
        if not active_id:
            raise RuntimeError("No active snapshot available. Call init_from_manifest first.")
        return self.load_snapshot(str(active_id))

    def list_snapshots(self) -> list[DatasetSnapshot]:
        """Возвращает хронологический список всех сохранённых снапшотов."""
        index_data = self._load_index()
        return [DatasetSnapshot.from_dict(entry["snapshot"]) for entry in index_data["snapshots"]]

    def get_active_manifest(self) -> pd.DataFrame:
        """Возвращает таблицу манифеста для активного снапшота."""
        _, manifest_df = self.load_active_snapshot()
        return manifest_df
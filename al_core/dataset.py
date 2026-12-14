from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
SPLIT_DIR_ALIASES: dict[str, str] = {
    "train": "train_pool",
    "train_pool": "train_pool",
    "val": "val_fixed",
    "val_fixed": "val_fixed",
    "test": "test_isolated",
    "test_isolated": "test_isolated",
}


@dataclass(frozen=True)
class ScanOptions:
    """Параметры сканирования каталога изображений и извлечения меток/разметки."""

    task_mode: Literal["classification", "segmentation"] = "classification"
    extensions: tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS
    default_split: Literal["train_pool", "val_fixed", "test_isolated"] = "train_pool"
    unlabeled_token: str = "unlabeled"
    segmentation_labeled_token: str = "labeled_seg"


def discover_image_files(
    source_dir: Path | str,
    extensions: tuple[str, ...] = SUPPORTED_IMAGE_EXTENSIONS,
) -> list[Path]:
    """Рекурсивно находит все файлы изображений в каталоге без ограничения количества."""
    root = Path(source_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    normalized_exts = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in extensions
    }
    found: list[Path] = []
    for candidate in root.rglob("*"):
        if candidate.is_file() and candidate.suffix.lower() in normalized_exts:
            found.append(candidate)

    found.sort(key=lambda p: str(p).lower())
    return found


def _infer_split_from_hierarchy(img_path: Path, root: Path, default_split: str) -> str:
    """Определяет сплит по именам родительских каталогов, если они соответствуют train/val/test."""
    if img_path.parent == root:
        return default_split

    parent_low = img_path.parent.name.strip().lower()
    if parent_low in SPLIT_DIR_ALIASES:
        return SPLIT_DIR_ALIASES[parent_low]

    grandparent = img_path.parent.parent if img_path.parent.parent != root else None
    if grandparent is not None:
        gp_low = grandparent.name.strip().lower()
        if gp_low in SPLIT_DIR_ALIASES:
            return SPLIT_DIR_ALIASES[gp_low]

    return default_split


def _resolve_classification_label(
    img_path: Path,
    root: Path,
    unlabeled_token: str,
) -> str:
    """Читает метку класса для задачи классификации из имени родительской папки."""
    if img_path.parent == root:
        return unlabeled_token

    parent_name = img_path.parent.name.strip()
    if not parent_name or parent_name.lower() in SPLIT_DIR_ALIASES:
        return unlabeled_token

    return parent_name


def _resolve_segmentation_annotation(
    img_path: Path,
    labeled_token: str,
    unlabeled_token: str,
) -> tuple[bool, str, str]:
    """Ищет файл аннотации/маски для сегментации по stem рядом с изображением или в labels/masks."""
    candidate_paths: list[Path] = [
        img_path.with_suffix(".txt"),
        img_path.with_suffix(".png"),
    ]
    if img_path.parent.parent != img_path.parent:
        candidate_paths.extend(
            [
                img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
                img_path.parent.parent / "masks" / f"{img_path.stem}.png",
            ]
        )

    for cand in candidate_paths:
        if cand.exists() and cand.is_file():
            return True, str(cand), labeled_token

    return False, "", unlabeled_token


def _compute_file_sha256_short(path: Path) -> str:
    """Возвращает короткий SHA-256 хэш пути файла для детерминированного sample_id."""
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()
    return digest[:12]


def scan_dataset_directory(
    source_dir: Path | str,
    options: ScanOptions | None = None,
) -> pd.DataFrame:
    """Сканирует каталог изображений без лимита и строит таблицу примеров для классификации или сегментации."""
    opts = options or ScanOptions()
    mode = opts.task_mode.lower().strip()
    if mode not in {"classification", "segmentation"}:
        raise ValueError(f"Unsupported task_mode '{opts.task_mode}'.")

    root = Path(source_dir).expanduser().resolve()
    image_paths = discover_image_files(root, extensions=opts.extensions)

    records: list[dict[str, Any]] = []
    for idx, img_path in enumerate(image_paths):
        split_name = _infer_split_from_hierarchy(img_path, root=root, default_split=opts.default_split)
        file_size_bytes = int(img_path.stat().st_size)
        path_hash = _compute_file_sha256_short(img_path)

        gt_class = opts.unlabeled_token
        has_annotation = False
        annotation_path = ""

        if mode == "classification":
            gt_class = _resolve_classification_label(
                img_path=img_path,
                root=root,
                unlabeled_token=opts.unlabeled_token,
            )
        else:
            has_annotation, annotation_path, gt_class = _resolve_segmentation_annotation(
                img_path=img_path,
                labeled_token=opts.segmentation_labeled_token,
                unlabeled_token=opts.unlabeled_token,
            )

        records.append(
            {
                "row_id": int(idx),
                "sample_id": f"{img_path.stem}_{path_hash}",
                "file_path": str(img_path),
                "stem": img_path.stem,
                "ext": img_path.suffix.lower(),
                "file_size_bytes": file_size_bytes,
                "task_mode": mode,
                "split": split_name,
                "gt_class": gt_class,
                "has_annotation": bool(has_annotation),
                "annotation_path": annotation_path,
                "pool_mode": "standard",
                "is_duplicate": False,
                "canonical_row_id": int(idx),
            }
        )

    columns = [
        "row_id",
        "sample_id",
        "file_path",
        "stem",
        "ext",
        "file_size_bytes",
        "task_mode",
        "split",
        "gt_class",
        "has_annotation",
        "annotation_path",
        "pool_mode",
        "is_duplicate",
        "canonical_row_id",
    ]
    if not records:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(records, columns=columns)
    df["row_id"] = df["row_id"].astype(np.int64)
    df["file_size_bytes"] = df["file_size_bytes"].astype(np.int64)
    df["has_annotation"] = df["has_annotation"].astype(bool)
    df["is_duplicate"] = df["is_duplicate"].astype(bool)
    df["canonical_row_id"] = df["canonical_row_id"].astype(np.int64)
    return df


def attach_external_manifest(
    scanned_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    task_mode: Literal["classification", "segmentation"] = "classification",
    unlabeled_token: str = "unlabeled",
    segmentation_labeled_token: str = "labeled_seg",
) -> pd.DataFrame:
    """Подмешивает метки, сплиты и пути к аннотациям из внешнего манифеста по stem или file_path."""
    if scanned_df.empty or manifest_df.empty:
        return scanned_df.copy()

    result = scanned_df.copy()
    ext = manifest_df.copy()

    if "stem" not in ext.columns and "file_path" in ext.columns:
        ext["stem"] = ext["file_path"].astype(str).map(lambda p: Path(p).stem)

    if "stem" not in ext.columns:
        return result

    ext["stem"] = ext["stem"].astype(str)

    if "gt_class" in ext.columns:
        valid_cls = ext[ext["gt_class"].notna() & (ext["gt_class"].astype(str).str.strip() != "")]
        valid_cls = valid_cls.drop_duplicates(subset=["stem"], keep="first")
        cls_map = valid_cls.set_index("stem")["gt_class"].astype(str).to_dict()
        mapped_cls = result["stem"].map(cls_map)
        result["gt_class"] = np.where(mapped_cls.notna(), mapped_cls, result["gt_class"])

    if "split" in ext.columns:
        valid_split = ext[ext["split"].notna() & (ext["split"].astype(str).str.strip() != "")]
        valid_split = valid_split.drop_duplicates(subset=["stem"], keep="first")
        split_map = valid_split.set_index("stem")["split"].astype(str).to_dict()
        mapped_split = result["stem"].map(split_map)
        result["split"] = np.where(mapped_split.notna(), mapped_split, result["split"])

    if task_mode.lower().strip() == "segmentation":
        ann_col: str | None = None
        for cand_col in ("annotation_path", "mask_path", "label_path"):
            if cand_col in ext.columns:
                ann_col = cand_col
                break

        if ann_col is not None:
            valid_ann = ext[ext[ann_col].notna() & (ext[ann_col].astype(str).str.strip() != "")]
            valid_ann = valid_ann.drop_duplicates(subset=["stem"], keep="first")
            ann_map = valid_ann.set_index("stem")[ann_col].astype(str).to_dict()
            mapped_ann = result["stem"].map(ann_map)
            result["annotation_path"] = np.where(
                mapped_ann.notna(), mapped_ann, result["annotation_path"]
            )
            result["has_annotation"] = result["annotation_path"].astype(str).str.strip().str.len() > 0
            result["gt_class"] = np.where(
                result["has_annotation"],
                segmentation_labeled_token,
                np.where(
                    result["gt_class"].astype(str).str.strip() == "",
                    unlabeled_token,
                    result["gt_class"],
                ),
            )

    result["row_id"] = np.arange(len(result), dtype=np.int64)
    result["canonical_row_id"] = result["row_id"]
    return result

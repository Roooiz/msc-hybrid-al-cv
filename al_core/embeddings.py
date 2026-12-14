from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from PIL import Image, ImageOps

from al_core.device import DeviceInfo, DevicePreference, resolve_device


@dataclass(frozen=True)
class EmbeddingConfig:
    """Конфигурация экстрактора эмбеддингов для бэкендов DINOv2, CLIP и YOLO."""

    model_name: str = "facebook/dinov2-small"
    backend: Literal["dinov2", "clip", "yolo"] = "dinov2"
    pooling: Literal["cls", "mean", "max", "flatten"] = "mean"
    normalize_l2: bool = True
    batch_size: int = 64
    device: str | None = None
    strict_device: bool = False
    eps: float = 1e-12

    def to_dict(self) -> dict[str, Any]:
        """Преобразует конфигурацию в обычный словарь для сериализации в JSON."""
        return asdict(self)


def _to_numpy_float32(tensor: Any) -> np.ndarray:
    """Конвертирует тензор PyTorch или массив NumPy в ndarray с типом float32."""
    if hasattr(tensor, "detach"):
        arr = tensor.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor)
    return arr.astype(np.float32, copy=False)


def pool_tensor_to_2d(tensor: Any, pooling: str = "mean") -> np.ndarray:
    """Приводит 2D, 3D или 4D тензор признаков к двумерному массиву формы (B, D) (float32)."""
    arr = _to_numpy_float32(tensor)
    mode = pooling.lower().strip()

    if arr.ndim == 1:
        return arr.reshape(1, -1)

    if arr.ndim == 2:
        return arr

    if arr.ndim == 3:
        # Ожидается форма (B, Tokens, D)
        if mode == "cls":
            pooled = arr[:, 0, :]
        elif mode == "mean":
            pooled = np.mean(arr, axis=1)
        elif mode == "max":
            pooled = np.max(arr, axis=1)
        elif mode == "flatten":
            pooled = arr.reshape(arr.shape[0], -1)
        else:
            raise ValueError(f"Unsupported pooling mode '{pooling}' for 3D tensor.")
        return pooled.astype(np.float32, copy=False)

    if arr.ndim == 4:
        # Ожидается форма (B, C, H, W)
        if mode in {"mean", "cls"}:
            pooled = np.mean(arr, axis=(2, 3))
        elif mode == "max":
            pooled = np.max(arr, axis=(2, 3))
        elif mode == "flatten":
            pooled = arr.reshape(arr.shape[0], -1)
        else:
            raise ValueError(f"Unsupported pooling mode '{pooling}' for 4D tensor.")
        return pooled.astype(np.float32, copy=False)

    raise ValueError(f"Unsupported tensor rank {arr.ndim} for pooling.")


def l2_normalize_embeddings(embeddings: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Выполняет L2-нормализацию векторов по строкам с защитой знаменателя через max(||v||_2, eps)."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {arr.shape}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(eps))
    normalized = arr / safe_norms
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def align_embeddings_by_row_ids(
    embeddings: np.ndarray,
    cached_row_ids: np.ndarray,
    target_row_ids: np.ndarray,
) -> np.ndarray:
    """Выравнивает матрицу эмбеддингов под target_row_ids с использованием словаря позиций id_to_pos."""
    emb_arr = np.asarray(embeddings, dtype=np.float32)
    cached_ids = np.asarray(cached_row_ids, dtype=np.int64).ravel()
    target_ids = np.asarray(target_row_ids, dtype=np.int64).ravel()

    if emb_arr.ndim != 2 or emb_arr.shape[0] != len(cached_ids):
        raise ValueError(
            f"Embeddings shape {emb_arr.shape} does not match cached_row_ids length {len(cached_ids)}."
        )

    id_to_pos: dict[int, int] = {int(rid): int(pos) for pos, rid in enumerate(cached_ids)}
    missing_ids = [int(rid) for rid in target_ids if int(rid) not in id_to_pos]
    if missing_ids:
        preview = missing_ids[:10]
        raise KeyError(
            f"Missing {len(missing_ids)} target row_ids in cached embeddings (sample: {preview})."
        )

    positions = [id_to_pos[int(rid)] for rid in target_ids]
    aligned = emb_arr[positions]
    return np.ascontiguousarray(aligned, dtype=np.float32)


def _load_rgb_image(path: Path | str) -> Image.Image:
    """Открывает изображение с диска, применяет EXIF-ориентацию и приводит к формату RGB."""
    with Image.open(Path(path)) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def _compute_row_ids_hash(row_ids: np.ndarray) -> str:
    """Вычисляет SHA-256 хэш упорядоченного массива row_ids (int64)."""
    ids_int64 = np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64).ravel())
    return hashlib.sha256(ids_int64.tobytes()).hexdigest()


class EmbeddingExtractor:
    """Извлекает, нормализует, кэширует и выравнивает эмбеддинги изображений для разных бэкендов."""

    def __init__(self, config: EmbeddingConfig) -> None:
        """Инициализирует конфигурацию и ленивые поля модели/процессора/устройства."""
        if config.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {config.batch_size}.")
        self.config = config
        self._torch: Any = None
        self._device: Any = None
        self._device_info: DeviceInfo | None = None
        self._hf_model: Any = None
        self._hf_processor: Any = None
        self._yolo_model: Any = None
        self._yolo_layer_features: list[Any] = []

    def get_device_info(self) -> DeviceInfo:
        """Возвращает актуальную диагностику устройства, разрешённого через al_core.device."""
        self._resolve_torch_device()
        assert self._device_info is not None
        return self._device_info

    def _resolve_torch_device(self) -> Any:
        """Определяет и кэширует устройство выполнения для PyTorch через al_core.device."""
        if self._device is not None and self._device_info is not None:
            return self._device

        raw_dev = (self.config.device or "auto").strip().lower()
        cuda_index = 0
        pref: DevicePreference = "auto"

        if raw_dev.startswith("cuda"):
            pref = "cuda"
            if ":" in raw_dev:
                _, idx_str = raw_dev.split(":", 1)
                if idx_str.isdigit():
                    cuda_index = int(idx_str)
        elif raw_dev in {"auto", "cpu", "mps"}:
            pref = raw_dev  # type: ignore[assignment]

        info = resolve_device(
            preference=pref,
            strict=self.config.strict_device,
            cuda_index=cuda_index,
        )
        self._device_info = info

        if info.torch_installed:
            if self._torch is None:
                import torch  # type: ignore[import-not-found]

                self._torch = torch
            self._device = self._torch.device(info.torch_device)
        else:
            self._device = info.torch_device

        return self._device

    def _ensure_hf_model(self) -> None:
        """Загружает модель и процессор Hugging Face для DINOv2 или CLIP при первом обращении."""
        if self._hf_model is not None and self._hf_processor is not None:
            return

        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor  # type: ignore[import-not-found]

        device = self._resolve_torch_device()
        backend = self.config.backend.lower().strip()
        model_name = self.config.model_name

        if backend == "dinov2":
            if model_name == "dinov2_vits14":
                model_name = "facebook/dinov2-small"
            self._hf_processor = AutoImageProcessor.from_pretrained(model_name)
            self._hf_model = AutoModel.from_pretrained(model_name).to(device)
            self._hf_model.eval()
        elif backend == "clip":
            self._hf_processor = CLIPProcessor.from_pretrained(model_name)
            self._hf_model = CLIPModel.from_pretrained(model_name).to(device)
            self._hf_model.eval()
        else:
            raise ValueError(f"Unsupported Hugging Face backend '{self.config.backend}'.")

    def _ensure_yolo_model(self) -> None:
        """Загружает модель Ultralytics YOLO (исправляя опечатку 'yololin-cls.pt' -> 'yolo11n-cls.pt')."""
        if self._yolo_model is not None:
            return

        from ultralytics import YOLO  # type: ignore[import-not-found]

        weights = self.config.model_name.strip()
        if weights == "yololin-cls.pt":
            weights = "yolo11n-cls.pt"

        device = self._resolve_torch_device()
        model = YOLO(weights)
        try:
            model.to(str(device))
        except Exception:
            pass
        self._yolo_model = model

        # Регистрируем hook на предпоследний модуль backbone/neck для получения пространственных признаков
        inner_model = getattr(getattr(self._yolo_model, "model", None), "model", None)
        if inner_model is not None and len(inner_model) >= 2:
            target_layer = inner_model[-2]

            def _hook(_module: Any, _inputs: Any, output: Any) -> None:
                self._yolo_layer_features.append(output)

            target_layer.register_forward_hook(_hook)

    def _encode_batch_hf(self, images: list[Image.Image]) -> np.ndarray:
        """Кодирует батч PIL-изображений через DINOv2 или CLIP и возвращает матрицу (B, D)."""
        self._ensure_hf_model()
        torch = self._torch
        device = self._resolve_torch_device()
        backend = self.config.backend.lower().strip()

        with torch.inference_mode():
            if backend == "dinov2":
                inputs = self._hf_processor(images=images, return_tensors="pt").to(device)
                outputs = self._hf_model(**inputs)
                if self.config.pooling == "cls" and hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    feats = pool_tensor_to_2d(outputs.pooler_output, pooling="cls")
                else:
                    feats = pool_tensor_to_2d(outputs.last_hidden_state, pooling=self.config.pooling)
                return feats

            if backend == "clip":
                inputs = self._hf_processor(images=images, return_tensors="pt").to(device)
                if hasattr(self._hf_model, "get_image_features"):
                    img_feats = self._hf_model.get_image_features(**inputs)
                    feats = pool_tensor_to_2d(img_feats, pooling="cls")
                else:
                    vision_out = self._hf_model.vision_model(pixel_values=inputs["pixel_values"])
                    feats = pool_tensor_to_2d(vision_out.last_hidden_state, pooling=self.config.pooling)
                return feats

        raise ValueError(f"Unsupported backend '{self.config.backend}'.")

    def _encode_batch_yolo(self, images: list[Image.Image]) -> np.ndarray:
        """Кодирует батч PIL-изображений через Ultralytics YOLO и возвращает матрицу (B, D)."""
        self._ensure_yolo_model()
        torch = self._torch
        device = self._resolve_torch_device()
        batch_feats: list[np.ndarray] = []

        with torch.inference_mode():
            for img in images:
                self._yolo_layer_features.clear()
                results = self._yolo_model.predict(
                    source=img,
                    verbose=False,
                    device=str(device),
                )
                first_res = results[0] if len(results) > 0 else None

                if first_res is not None and getattr(first_res, "probs", None) is not None:
                    probs_data = getattr(first_res.probs, "data", None)
                    if probs_data is not None:
                        vec = pool_tensor_to_2d(probs_data, pooling="flatten")
                        batch_feats.append(vec[0])
                        continue

                if len(self._yolo_layer_features) > 0:
                    hook_out = self._yolo_layer_features[-1]
                    vec = pool_tensor_to_2d(hook_out, pooling=self.config.pooling)
                    batch_feats.append(vec[0])
                    continue

                if first_res is not None and getattr(first_res, "boxes", None) is not None:
                    boxes_data = getattr(first_res.boxes, "data", None)
                    if boxes_data is not None and len(boxes_data) > 0:
                        vec = pool_tensor_to_2d(boxes_data, pooling=self.config.pooling)
                        batch_feats.append(vec[0])
                        continue

                raise RuntimeError("YOLO model did not yield extractable feature representations.")

        return np.vstack(batch_feats).astype(np.float32, copy=False)

    def _encode_batch(self, images: list[Image.Image]) -> np.ndarray:
        """Маршрутизирует батч изображений в выбранный бэкенд ('dinov2', 'clip', 'yolo')."""
        backend = self.config.backend.lower().strip()
        if backend in {"dinov2", "clip"}:
            raw = self._encode_batch_hf(images)
        elif backend == "yolo":
            raw = self._encode_batch_yolo(images)
        else:
            raise ValueError(f"Unsupported backend '{self.config.backend}'.")

        if self.config.normalize_l2:
            return l2_normalize_embeddings(raw, eps=self.config.eps)
        return raw.astype(np.float32, copy=False)

    def compute_signature(self, row_ids: np.ndarray, file_paths: Sequence[str | Path]) -> str:
        """Вычисляет детерминированную сигнатуру конфигурации энкодера, row_ids и путей к файлам."""
        dev_resolved = self.get_device_info().resolved
        payload = {
            "config": self.config.to_dict(),
            "resolved_device": dev_resolved,
            "row_ids_hash": _compute_row_ids_hash(np.asarray(row_ids, dtype=np.int64)),
            "file_paths": [str(Path(p).as_posix()) for p in file_paths],
        }
        raw_bytes = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw_bytes).hexdigest()

    def save_cache(
        self,
        cache_dir: Path | str,
        embeddings: np.ndarray,
        row_ids: np.ndarray,
        meta: dict[str, Any],
    ) -> None:
        """Сохраняет embeddings.npy, row_ids.npy и embeddings_meta.json в директорию кэша."""
        target_dir = Path(cache_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        emb_arr = np.ascontiguousarray(np.asarray(embeddings, dtype=np.float32))
        ids_arr = np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64).ravel())

        if emb_arr.ndim != 2 or emb_arr.shape[0] != len(ids_arr):
            raise ValueError(
                f"Cannot save cache: embeddings shape {emb_arr.shape} != row_ids len {len(ids_arr)}."
            )

        np.save(target_dir / "embeddings.npy", emb_arr)
        np.save(target_dir / "row_ids.npy", ids_arr)

        full_meta = dict(meta)
        full_meta.setdefault("dim", int(emb_arr.shape[1]))
        full_meta.setdefault("n_samples", int(emb_arr.shape[0]))
        full_meta.setdefault("dtype", str(emb_arr.dtype))
        full_meta.setdefault("row_ids_hash", _compute_row_ids_hash(ids_arr))
        full_meta.setdefault("created_at", datetime.now(timezone.utc).isoformat())

        with (target_dir / "embeddings_meta.json").open("w", encoding="utf-8") as fh:
            json.dump(full_meta, fh, ensure_ascii=False, indent=2)

    def load_cache(
        self,
        cache_dir: Path | str,
        expected_row_ids: np.ndarray,
        expected_signature: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        """Загружает и проверяет кэш эмбеддингов, выравнивая его под expected_row_ids."""
        target_dir = Path(cache_dir)
        emb_path = target_dir / "embeddings.npy"
        ids_path = target_dir / "row_ids.npy"
        meta_path = target_dir / "embeddings_meta.json"

        if not (emb_path.exists() and ids_path.exists() and meta_path.exists()):
            return None

        with meta_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)

        if expected_signature is not None and meta.get("signature") != expected_signature:
            return None

        cached_emb = np.load(emb_path).astype(np.float32, copy=False)
        cached_ids = np.load(ids_path).astype(np.int64, copy=False).ravel()
        target_ids = np.asarray(expected_row_ids, dtype=np.int64).ravel()

        if len(cached_ids) != len(set(int(x) for x in cached_ids)):
            return None

        try:
            aligned_emb = align_embeddings_by_row_ids(cached_emb, cached_ids, target_ids)
        except KeyError:
            return None

        if self.config.normalize_l2:
            aligned_emb = l2_normalize_embeddings(aligned_emb, eps=self.config.eps)

        return aligned_emb, np.ascontiguousarray(target_ids, dtype=np.int64), meta

    def extract_from_images(
        self,
        image_paths: Sequence[Path | str],
        row_ids: np.ndarray,
        cache_dir: Path | str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Извлекает эмбеддинги по списку путей к изображениям с поддержкой кэширования и коллбэка."""
        paths = [Path(p) for p in image_paths]
        ids_arr = np.ascontiguousarray(np.asarray(row_ids, dtype=np.int64).ravel())

        if len(paths) != len(ids_arr):
            raise ValueError(
                f"Length mismatch: got {len(paths)} image_paths for {len(ids_arr)} row_ids."
            )

        dev_info = self.get_device_info()
        signature = self.compute_signature(ids_arr, paths)

        if cache_dir is not None:
            cached = self.load_cache(
                cache_dir=cache_dir,
                expected_row_ids=ids_arr,
                expected_signature=signature,
            )
            if cached is not None:
                if progress_callback is not None:
                    progress_callback(len(paths), len(paths))
                return cached

        all_batches: list[np.ndarray] = []
        total = len(paths)

        for start_idx in range(0, total, self.config.batch_size):
            end_idx = min(start_idx + self.config.batch_size, total)
            chunk_paths = paths[start_idx:end_idx]
            pil_images = [_load_rgb_image(p) for p in chunk_paths]
            batch_emb = self._encode_batch(pil_images)
            all_batches.append(batch_emb)

            if progress_callback is not None:
                progress_callback(end_idx, total)

        if len(all_batches) == 0:
            embeddings = np.zeros((0, 0), dtype=np.float32)
        else:
            embeddings = np.vstack(all_batches).astype(np.float32, copy=False)

        if self.config.normalize_l2 and embeddings.size > 0:
            embeddings = l2_normalize_embeddings(embeddings, eps=self.config.eps)

        meta: dict[str, Any] = {
            "model_name": self.config.model_name,
            "backend": self.config.backend,
            "pooling": self.config.pooling,
            "normalize_l2": bool(self.config.normalize_l2),
            "dtype": str(embeddings.dtype),
            "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
            "n_samples": int(len(ids_arr)),
            "device_info": dev_info.to_dict(),
            "signature": signature,
            "row_ids_hash": _compute_row_ids_hash(ids_arr),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        if cache_dir is not None:
            self.save_cache(
                cache_dir=cache_dir,
                embeddings=embeddings,
                row_ids=ids_arr,
                meta=meta,
            )

        return embeddings, ids_arr, meta

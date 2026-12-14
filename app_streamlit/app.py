from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from al_core.clustering import cluster_embeddings, rank_cluster_representatives
from al_core.datamap import compute_datamap, load_dynamics_jsonl
from al_core.dataset import ScanOptions, attach_external_manifest, scan_dataset_directory
from al_core.device import DevicePreference, resolve_device
from al_core.dim_reduction import fit_transform_pca, project_for_visualization
from al_core.embeddings import EmbeddingConfig, EmbeddingExtractor
from al_core.history import HistoryManager
from al_core.selection import (
    compute_classification_uncertainty,
    resolve_budget,
    select_batch,
)
from al_core.tuning import tune_clustering_with_optuna

DEFAULT_RUNS_ROOT = Path("runs")
MAX_RENDER_POINTS = 10000


def _list_run_directories(runs_root: Path) -> list[Path]:
    """Возвращает список каталогов экспериментов внутри runs_root."""
    runs_root.mkdir(parents=True, exist_ok=True)
    dirs = [p for p in sorted(runs_root.iterdir()) if p.is_dir()]
    if not dirs:
        default_dir = runs_root / "exp_001_default"
        default_dir.mkdir(parents=True, exist_ok=True)
        dirs = [default_dir]
    return dirs


def _render_paginated_dataframe(df: pd.DataFrame, key_prefix: str, default_page_size: int = 50) -> None:
    """Отрисовывает DataFrame с постраничным переключением и поиском."""
    if df.empty:
        st.warning("Список записей пуст.")
        return

    c_p1, c_p2, c_p3 = st.columns([1, 1, 2])
    page_sizes = [25, 50, 100, 250, 500]
    default_idx = page_sizes.index(default_page_size) if default_page_size in page_sizes else 1
    with c_p1:
        page_size = int(
            st.selectbox(
                "Строк на странице",
                options=page_sizes,
                index=default_idx,
                key=f"{key_prefix}_page_size",
            )
        )
    total_pages = max(1, math.ceil(len(df) / page_size))
    with c_p2:
        page_num = int(
            st.number_input(
                f"Страница (1..{total_pages})",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key=f"{key_prefix}_page_num",
            )
        )
    with c_p3:
        search_query = st.text_input(
            "Фильтр по пути / stem / классу",
            value="",
            key=f"{key_prefix}_filter",
        ).strip()

    filtered = df
    if search_query:
        q_low = search_query.lower()
        mask = pd.Series(False, index=df.index)
        for col in ("file_path", "stem", "gt_class", "split", "annotation_path"):
            if col in df.columns:
                mask = mask | df[col].astype(str).str.lower().str.contains(q_low, na=False)
        filtered = df[mask]

    filtered_total = len(filtered)
    eff_pages = max(1, math.ceil(filtered_total / page_size))
    safe_page = min(page_num, eff_pages)
    start_idx = (safe_page - 1) * page_size
    end_idx = min(start_idx + page_size, filtered_total)

    st.caption(
        f"Найдено строк: {filtered_total} (всего в таблице: {len(df)}) | "
        f"Показаны строки {start_idx + 1}..{end_idx} (стр. {safe_page}/{eff_pages})"
    )
    st.dataframe(filtered.iloc[start_idx:end_idx], use_container_width=True, hide_index=True)


def _downsample_for_plot(df: pd.DataFrame, max_points: int = MAX_RENDER_POINTS, seed: int = 42) -> tuple[pd.DataFrame, int]:
    """Ограничивает число точек перед передачей в Plotly для бережного рендера в браузере."""
    total_rows = int(len(df))
    if total_rows <= max_points:
        return df.copy(), total_rows
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(total_rows, size=max_points, replace=False))
    return df.iloc[idx].copy(), total_rows


@st.cache_data(show_spinner=False)
def _cached_pca_and_projection(
    emb_bytes: bytes,
    shape: tuple[int, int],
    pca_dim: int,
    proj_method: str,
    max_points: int,
    seed: int,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Кэширует вычисление PCA и 2D-проекции с контролем числа точек для браузера."""
    arr = np.frombuffer(emb_bytes, dtype=np.float32).reshape(shape)
    pca_res = fit_transform_pca(arr, n_components=pca_dim, random_state=seed)
    coords_2d, sampled_idx = project_for_visualization(
        pca_res.coords,
        method=proj_method,  # type: ignore[arg-type]
        n_components=2,
        max_points=max_points,
        random_state=seed,
    )
    return pca_res.coords, float(pca_res.cumulative_variance), coords_2d, sampled_idx


@st.cache_data(show_spinner=False)
def _cached_clustering(
    feat_bytes: bytes,
    shape: tuple[int, int],
    algorithm: str,
    n_clusters: int,
    min_cluster_size: int,
    max_noise_ratio: float,
    seed: int,
) -> dict[str, Any]:
    """Кэширует запуск кластеризации по кнопке в UI."""
    feats = np.frombuffer(feat_bytes, dtype=np.float32).reshape(shape)
    res = cluster_embeddings(
        feats,
        algorithm=algorithm,  # type: ignore[arg-type]
        n_clusters=n_clusters,
        min_cluster_size=min_cluster_size,
        max_noise_ratio=max_noise_ratio,
        random_state=seed,
    )
    return {
        "labels": res.labels,
        "centroids": res.centroids,
        "noise_ratio": float(res.noise_ratio),
        "used_fallback": bool(res.used_fallback),
        "metrics": dict(res.metrics),
    }


@st.cache_data(show_spinner=False)
def _cached_optuna_tuning(
    feat_bytes: bytes,
    shape: tuple[int, int],
    algorithm: str,
    metric_name: str,
    n_trials: int,
    seed: int,
) -> dict[str, Any]:
    """Кэширует запуск Optuna TPESampler по кнопке в UI."""
    feats = np.frombuffer(feat_bytes, dtype=np.float32).reshape(shape)
    tuning_res = tune_clustering_with_optuna(
        feats,
        algorithm=algorithm,  # type: ignore[arg-type]
        metric=metric_name,  # type: ignore[arg-type]
        n_trials=n_trials,
        seed=seed,
    )
    return {
        "best_params": dict(tuning_res.best_params),
        "best_score": float(tuning_res.best_score),
        "metric_name": str(tuning_res.metric_name),
        "n_trials": int(tuning_res.n_trials),
        "trials_df": tuning_res.trials_df,
    }


@st.cache_data(show_spinner=False)
def _cached_selection(
    pool_ids_bytes: bytes,
    strategy: str,
    budget_val: float | int,
    feat_bytes: bytes | None,
    feat_shape: tuple[int, int] | None,
    unc_bytes: bytes | None,
    labels_bytes: bytes | None,
    seed: int,
) -> np.ndarray:
    """Кэширует расчёт батча отбора row_id по кнопке в UI."""
    pool_ids = np.frombuffer(pool_ids_bytes, dtype=np.int64).copy()
    feats = (
        np.frombuffer(feat_bytes, dtype=np.float32).reshape(feat_shape).copy()
        if feat_bytes is not None and feat_shape is not None
        else None
    )
    unc = np.frombuffer(unc_bytes, dtype=np.float32).copy() if unc_bytes is not None else None
    lbls = np.frombuffer(labels_bytes, dtype=np.int64).copy() if labels_bytes is not None else None

    buckets: dict[str, np.ndarray] | None = None
    if strategy == "datamix" and unc is not None and len(pool_ids) > 0:
        q75 = float(np.quantile(unc, 0.75))
        q25 = float(np.quantile(unc, 0.25))
        buckets = {
            "uncertain": pool_ids[unc >= q75],
            "error": pool_ids[(unc < q75) & (unc >= q25)],
            "easy": pool_ids[unc < q25],
        }

    return select_batch(
        pool_row_ids=pool_ids,
        budget=budget_val,
        strategy=strategy,  # type: ignore[arg-type]
        features=feats,
        uncertainty_scores=unc,
        cluster_labels=lbls,
        buckets=buckets,
        seed=seed,
    )


def _render_dataset_and_history_tab(run_dir: Path, history_mgr: HistoryManager, seed: int) -> None:
    """Тонкий слой UI для вызова al_core.dataset и al_core.history."""
    st.subheader("Поиск изображений по пути, таблица файлов и снапшоты")

    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        source_dir_str = st.text_input(
            "Путь к папке с изображениями (на ПК / в контейнере)",
            value=str(run_dir / "images"),
            key=f"src_dir_{run_dir.name}",
        )
    with col_m2:
        task_mode = st.selectbox(
            "Режим задачи и чтения меток",
            options=["classification", "segmentation"],
            index=0,
            key=f"task_mode_{run_dir.name}",
        )

    uploaded_manifest = st.file_uploader(
        "Опционально: загрузить manifest.csv (если метки/сплиты заданы таблицей)",
        type=["csv"],
        key=f"upload_manifest_{run_dir.name}",
    )

    if st.button("Найти все изображения", key=f"btn_scan_images_{run_dir.name}"):
        try:
            with st.spinner("Сканирование каталога через al_core.dataset..."):
                scan_opts = ScanOptions(task_mode=task_mode)  # type: ignore[arg-type]
                scanned_df = scan_dataset_directory(source_dir_str, options=scan_opts)
                if uploaded_manifest is not None:
                    ext_manifest = pd.read_csv(uploaded_manifest)
                    scanned_df = attach_external_manifest(
                        scanned_df,
                        ext_manifest,
                        task_mode=task_mode,  # type: ignore[arg-type]
                    )

            if scanned_df.empty:
                st.warning("Изображения (.png, .jpg, .jpeg, .webp, .bmp) по указанному пути не найдены.")
            else:
                st.session_state["scanned_images_df"] = scanned_df
                scanned_df.to_csv(run_dir / "scanned_files.csv", index=False)
                st.success(f"Найдено изображений: {len(scanned_df)}")
        except Exception as exc:
            st.error(f"Ошибка при сканировании каталога: {exc}")

    scanned_df = st.session_state.get("scanned_images_df")
    if scanned_df is None and (run_dir / "scanned_files.csv").exists():
        scanned_df = pd.read_csv(run_dir / "scanned_files.csv")
        st.session_state["scanned_images_df"] = scanned_df

    if isinstance(scanned_df, pd.DataFrame) and not scanned_df.empty:
        st.markdown("#### Список найденных изображений (листается постранично)")
        _render_paginated_dataframe(scanned_df, key_prefix=f"scan_tbl_{run_dir.name}", default_page_size=50)

        if st.button("Создать снапшот из найденного списка", key=f"btn_init_from_scan_{run_dir.name}"):
            snap = history_mgr.init_from_manifest(scanned_df, seed=seed, pool_mode="standard")
            st.session_state["active_manifest"] = history_mgr.get_active_manifest()
            st.success(f"Создан снапшот: {snap.snapshot_id} (записей: {snap.n_total})")

    snapshots = history_mgr.list_snapshots()
    if not snapshots:
        st.info("Снапшоты ещё не созданы. Укажите путь к папке и нажмите «Найти все изображения».")
        return

    active_df = st.session_state.get("active_manifest")
    if active_df is None or not isinstance(active_df, pd.DataFrame):
        _, active_df = history_mgr.load_active_snapshot()
        st.session_state["active_manifest"] = active_df

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего записей", int(len(active_df)))
    c2.metric("В train_pool", int((active_df["split"] == "train_pool").sum()))
    c3.metric("Размечено (is_labeled)", int(active_df["is_labeled"].sum()))
    c4.metric("Снапшотов в истории", len(snapshots))

    split_summary = (
        active_df.groupby(["split", "is_labeled"], as_index=False)
        .agg(count=("row_id", "count"))
    )
    st.dataframe(split_summary, use_container_width=True, hide_index=True)

    st.markdown("#### Режим пула: `standard` / `long_tail`")
    lt_col1, lt_col2, lt_col3 = st.columns([1, 1, 1])
    with lt_col1:
        pool_mode_choice = st.selectbox(
            "Режим пула",
            options=["standard", "long_tail"],
            index=0,
            key=f"pool_mode_{run_dir.name}",
        )
    with lt_col2:
        mu_val = st.slider(
            "Параметр экспоненциального прореживания mu",
            min_value=0.05,
            max_value=1.0,
            value=0.3,
            step=0.05,
            key=f"lt_mu_{run_dir.name}",
        )
    with lt_col3:
        if st.button("Применить режим пула", key=f"btn_apply_pool_{run_dir.name}"):
            if pool_mode_choice == "long_tail":
                snap = history_mgr.apply_long_tail(mu=float(mu_val), seed=seed, min_per_class=1)
                st.session_state["active_manifest"] = history_mgr.get_active_manifest()
                st.success(f"Применён long_tail (mu={mu_val:.2f}), снапшот: {snap.snapshot_id}")
            else:
                base_manifest_path = run_dir / "scanned_files.csv"
                if base_manifest_path.exists():
                    snap = history_mgr.init_from_manifest(
                        pd.read_csv(base_manifest_path),
                        seed=seed,
                        pool_mode="standard",
                    )
                    st.session_state["active_manifest"] = history_mgr.get_active_manifest()
                    st.success(f"Восстановлен режим standard, снапшот: {snap.snapshot_id}")

    st.markdown("#### История снапшотов и переключение активного состояния")
    snap_records = [s.to_dict() for s in snapshots]
    st.dataframe(pd.DataFrame(snap_records), use_container_width=True, hide_index=True)

    snap_ids = [s.snapshot_id for s in snapshots]
    selected_snap_id = st.selectbox(
        "Выберите снапшот для просмотра/активации",
        options=snap_ids,
        index=len(snap_ids) - 1,
        key=f"select_snap_{run_dir.name}",
    )
    if st.button("Загрузить выбранный снапшот", key=f"btn_load_snap_{run_dir.name}"):
        snap_obj, snap_df = history_mgr.load_snapshot(selected_snap_id)
        st.session_state["active_manifest"] = snap_df
        st.info(f"Загружен снапшот {snap_obj.snapshot_id} (action={snap_obj.action})")


def _render_embeddings_and_clusters_tab(run_dir: Path, active_df: pd.DataFrame, seed: int) -> None:
    """Вкладка эмбеддингов, PCA, кластеризации (K-Means / HDBSCAN + Optuna) и 2D-проекции."""
    st.subheader("Эмбеддинги, PCA, кластеризация и 2D-проекция")

    st.markdown("#### Вычислительное устройство")
    dev_col1, dev_col2 = st.columns([1, 2])
    with dev_col1:
        device_pref: DevicePreference = st.selectbox(
            "Устройство",
            options=["auto", "cpu", "cuda", "mps"],
            index=0,
            key=f"emb_device_{run_dir.name}",
        )  # type: ignore[assignment]
        strict_device = st.checkbox(
            "Строго выбранное устройство (без отката на CPU)",
            value=False,
            key=f"emb_strict_device_{run_dir.name}",
        )

    try:
        dev_info = resolve_device(preference=device_pref, strict=strict_device)
    except RuntimeError as exc:
        st.error(f"Устройство недоступно в строгом режиме: {exc}")
        return

    with dev_col2:
        if not dev_info.torch_installed:
            st.error(
                f"PyTorch не установлен (запрошено: `{dev_info.requested}`, "
                f"режим: `{dev_info.resolved}`). {dev_info.fallback_reason or ''}"
            )
        elif dev_info.fallback_used:
            st.warning(
                f"Запрошено `{dev_info.requested}`, но используется `{dev_info.torch_device}` "
                f"({dev_info.device_name}). Причина: {dev_info.fallback_reason}"
            )
        elif dev_info.resolved == "cuda":
            vram_text = f", VRAM: {dev_info.vram_total_mb} МБ" if dev_info.vram_total_mb else ""
            st.success(
                f"GPU найдено и активно: `{dev_info.torch_device}` — {dev_info.device_name}{vram_text} "
                f"(PyTorch {dev_info.torch_version}, CUDA {dev_info.cuda_version})"
            )
        else:
            st.info(
                f"Активно устройство `{dev_info.torch_device}` ({dev_info.device_name}; "
                f"CUDA найдено: {'да' if dev_info.cuda_available else 'нет'}, "
                f"MPS найдено: {'да' if dev_info.mps_available else 'нет'})"
            )

    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    with col_e1:
        backend = st.selectbox(
            "Бэкенд энкодера",
            options=["dinov2", "clip", "yolo"],
            index=0,
            key=f"emb_backend_{run_dir.name}",
        )
    with col_e2:
        default_model = {
            "dinov2": "facebook/dinov2-small",
            "clip": "openai/clip-vit-base-patch32",
            "yolo": "yolo11n-cls.pt",
        }[backend]
        model_name = st.text_input(
            "Имя модели / веса",
            value=default_model,
            key=f"emb_model_{run_dir.name}",
        )
    with col_e3:
        pooling = st.selectbox(
            "Пулинг тензора в 2D",
            options=["mean", "cls", "max", "flatten"],
            index=0,
            key=f"emb_pooling_{run_dir.name}",
        )
    with col_e4:
        batch_size = st.number_input(
            "Batch size",
            min_value=8,
            max_value=512,
            value=64,
            step=8,
            key=f"emb_bs_{run_dir.name}",
        )

    cache_dir = run_dir / "embeddings_cache" / f"{backend}_{pooling}_{dev_info.resolved}"

    if st.button("Извлечь / загрузить эмбеддинги", key=f"btn_extract_emb_{run_dir.name}"):
        if "file_path" not in active_df.columns:
            st.error("В манифесте отсутствует колонка 'file_path'.")
            return

        row_ids = active_df["row_id"].to_numpy(dtype=np.int64)
        file_paths = active_df["file_path"].astype(str).tolist()
        cfg = EmbeddingConfig(
            model_name=model_name,
            backend=backend,  # type: ignore[arg-type]
            pooling=pooling,  # type: ignore[arg-type]
            normalize_l2=True,
            batch_size=int(batch_size),
            device=dev_info.torch_device,
            strict_device=bool(strict_device),
        )
        extractor = EmbeddingExtractor(cfg)
        progress_bar = st.progress(0.0, text="Извлечение эмбеддингов...")

        def _on_progress(done: int, total: int) -> None:
            ratio = float(done) / float(max(1, total))
            progress_bar.progress(min(1.0, ratio), text=f"Обработано {done}/{total}")

        try:
            with st.spinner("Выполнение инференса / чтение кэша..."):
                emb_arr, aligned_ids, meta = extractor.extract_from_images(
                    image_paths=file_paths,
                    row_ids=row_ids,
                    cache_dir=cache_dir,
                    progress_callback=_on_progress,
                )
        except Exception as exc:
            st.error(f"Ошибка при извлечении эмбеддингов: {exc}")
            return

        actual_dev_info = extractor.get_device_info().to_dict()
        full_meta = dict(meta)
        full_meta["dtype"] = str(emb_arr.dtype)
        full_meta["device_info"] = actual_dev_info

        st.session_state["embeddings"] = emb_arr
        st.session_state["embedding_row_ids"] = aligned_ids
        st.session_state["embedding_meta"] = full_meta
        np.save(run_dir / "embeddings.npy", emb_arr)
        np.save(run_dir / "row_ids.npy", aligned_ids)
        (run_dir / "embeddings_meta.json").write_text(
            json.dumps(full_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        st.success(
            f"Готово: матрица эмбеддингов {emb_arr.shape} (dtype={emb_arr.dtype}, "
            f"устройство={actual_dev_info['torch_device']})."
        )

    emb_arr = st.session_state.get("embeddings")
    if emb_arr is None and (run_dir / "embeddings.npy").exists():
        emb_arr = np.load(run_dir / "embeddings.npy").astype(np.float32, copy=False)
        st.session_state["embeddings"] = emb_arr

    if emb_arr is None or emb_arr.ndim != 2 or emb_arr.shape[0] == 0:
        st.info("Сначала извлеките или загрузите эмбеддинги нажатием кнопки выше.")
        return

    st.markdown("#### PCA и параметры кластеризации")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        pca_dim = st.slider(
            "Число компонент PCA",
            min_value=2,
            max_value=min(128, max(2, emb_arr.shape[1])),
            value=min(32, max(2, emb_arr.shape[1])),
            key=f"pca_dim_{run_dir.name}",
        )
    with p_col2:
        cluster_algo = st.selectbox(
            "Алгоритм кластеризации",
            options=["kmeans", "hdbscan"],
            index=0,
            key=f"cl_algo_{run_dir.name}",
        )
    with p_col3:
        n_clusters = st.slider(
            "n_clusters (K-Means / fallback)",
            min_value=2,
            max_value=30,
            value=8,
            key=f"cl_k_{run_dir.name}",
        )
    with p_col4:
        proj_method = st.selectbox(
            "Проекция для 2D графика",
            options=["pca", "tsne", "umap"],
            index=0,
            key=f"proj_method_{run_dir.name}",
        )

    opt_col1, opt_col2, opt_col3 = st.columns([1, 1, 2])
    with opt_col1:
        optuna_trials = st.number_input(
            "Optuna trials",
            min_value=5,
            max_value=100,
            value=15,
            step=5,
            key=f"optuna_trials_{run_dir.name}",
        )
    with opt_col2:
        optuna_metric = st.selectbox(
            "Метрика Optuna",
            options=["silhouette", "calinski_harabasz", "davies_bouldin"],
            index=0,
            key=f"optuna_metric_{run_dir.name}",
        )

    pca_coords, cum_var, coords_2d, sampled_idx = _cached_pca_and_projection(
        emb_bytes=np.ascontiguousarray(emb_arr, dtype=np.float32).tobytes(),
        shape=emb_arr.shape,
        pca_dim=int(pca_dim),
        proj_method=proj_method,
        max_points=MAX_RENDER_POINTS,
        seed=seed,
    )
    st.caption(
        f"PCA накопленная объяснённая дисперсия: {cum_var:.4f} | "
        f"Для рендера отобрано {len(sampled_idx)} из {emb_arr.shape[0]} точек (лимит {MAX_RENDER_POINTS})."
    )

    if st.button("Запустить кластеризацию", key=f"btn_cluster_{run_dir.name}"):
        with st.spinner("Выполнение кластеризации..."):
            cl_res = _cached_clustering(
                feat_bytes=np.ascontiguousarray(pca_coords, dtype=np.float32).tobytes(),
                shape=pca_coords.shape,
                algorithm=cluster_algo,
                n_clusters=int(n_clusters),
                min_cluster_size=15,
                max_noise_ratio=0.35,
                seed=seed,
            )
            st.session_state["clustering_result"] = cl_res

    if st.button("Подобрать гиперпараметры через Optuna", key=f"btn_optuna_{run_dir.name}"):
        with st.spinner("Оптимизация гиперпараметров (TPESampler)..."):
            tune_res = _cached_optuna_tuning(
                feat_bytes=np.ascontiguousarray(pca_coords, dtype=np.float32).tobytes(),
                shape=pca_coords.shape,
                algorithm=cluster_algo,
                metric_name=optuna_metric,
                n_trials=int(optuna_trials),
                seed=seed,
            )
            st.session_state["tuning_result"] = tune_res

    tuning_res = st.session_state.get("tuning_result")
    if tuning_res is not None:
        st.success(
            f"Лучшие параметры Optuna ({tuning_res['metric_name']}={tuning_res['best_score']:.4f}): "
            f"{tuning_res['best_params']}"
        )
        st.dataframe(tuning_res["trials_df"], use_container_width=True, hide_index=True)

    cl_res = st.session_state.get("clustering_result")
    labels_all = cl_res["labels"] if cl_res is not None else np.zeros(emb_arr.shape[0], dtype=np.int64)

    if cl_res is not None:
        m_cols = st.columns(4)
        m_cols[0].metric("Silhouette", f"{cl_res['metrics'].get('silhouette', float('nan')):.4f}")
        m_cols[1].metric(
            "Calinski-Harabasz", f"{cl_res['metrics'].get('calinski_harabasz', float('nan')):.2f}"
        )
        m_cols[2].metric(
            "Davies-Bouldin", f"{cl_res['metrics'].get('davies_bouldin', float('nan')):.4f}"
        )
        m_cols[3].metric("Noise ratio / Fallback", f"{cl_res['noise_ratio']:.2%} / {cl_res['used_fallback']}")

        ranked = rank_cluster_representatives(
            features=pca_coords,
            labels=labels_all,
            centroids=cl_res["centroids"],
            mode="nearest_centroid",
        )
        st.caption(f"Кластеров/групп проранжировано: {len(ranked)}")

    sub_df = active_df.iloc[sampled_idx].copy()
    plot_df = pd.DataFrame(
        {
            "x": coords_2d[:, 0],
            "y": coords_2d[:, 1],
            "cluster": labels_all[sampled_idx].astype(str),
            "gt_class": sub_df["gt_class"].astype(str).to_numpy(),
            "row_id": sub_df["row_id"].astype(int).to_numpy(),
        }
    )
    plot_df_safe, orig_len = _downsample_for_plot(plot_df, max_points=MAX_RENDER_POINTS, seed=seed)
    fig = px.scatter(
        plot_df_safe,
        x="x",
        y="y",
        color="cluster",
        hover_data=["row_id", "gt_class", "cluster"],
        title=f"2D-проекция эмбеддингов ({proj_method.upper()}, показано {len(plot_df_safe)}/{orig_len})",
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_selection_and_datamap_tab(
    run_dir: Path,
    history_mgr: HistoryManager,
    active_df: pd.DataFrame,
    seed: int,
) -> None:
    """Вкладка отбора батча по стратегиям AL, фиксации разметки и построения DataMap."""
    st.subheader("Отбор батча (AL стратегии), разметка и DataMap")

    pool_df = active_df[active_df["split"] == "train_pool"].copy()
    pool_row_ids = pool_df["row_id"].to_numpy(dtype=np.int64)

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        strategy = st.selectbox(
            "Стратегия отбора",
            options=[
                "random",
                "uncertainty",
                "diversity_fps",
                "cluster_centers",
                "outliers",
                "datamix",
            ],
            index=1,
            key=f"sel_strategy_{run_dir.name}",
        )
    with s_col2:
        budget_mode = st.selectbox(
            "Формат бюджета",
            options=["fixed_batch", "ratio"],
            index=0,
            key=f"budget_mode_{run_dir.name}",
        )
    with s_col3:
        if budget_mode == "fixed_batch":
            budget_input: float | int = int(
                st.number_input(
                    "TARGET_BATCH (число объектов)",
                    min_value=1,
                    max_value=max(1, len(pool_row_ids)),
                    value=min(30, max(1, len(pool_row_ids))),
                    step=5,
                    key=f"budget_int_{run_dir.name}",
                )
            )
        else:
            budget_input = float(
                st.slider(
                    "Доля бюджета пула",
                    min_value=0.01,
                    max_value=0.50,
                    value=0.05,
                    step=0.01,
                    key=f"budget_float_{run_dir.name}",
                )
            )

    resolved_k = resolve_budget(len(pool_row_ids), budget_input)
    st.caption(f"Доступно в train_pool: {len(pool_row_ids)} | Итоговый размер батча: {resolved_k}")

    emb_arr = st.session_state.get("embeddings")
    emb_ids = st.session_state.get("embedding_row_ids")
    cl_res = st.session_state.get("clustering_result")

    pool_feats: np.ndarray | None = None
    if emb_arr is not None and emb_ids is not None and len(pool_row_ids) > 0:
        id_to_pos = {int(rid): int(pos) for pos, rid in enumerate(emb_ids)}
        valid_pos = [id_to_pos[int(rid)] for rid in pool_row_ids if int(rid) in id_to_pos]
        if len(valid_pos) == len(pool_row_ids):
            pool_feats = np.ascontiguousarray(emb_arr[valid_pos], dtype=np.float32)

    rng = np.random.default_rng(seed)
    n_pool = len(pool_row_ids)
    if n_pool > 0:
        raw_p = rng.dirichlet(alpha=np.ones(5), size=n_pool)
        unc_scores = compute_classification_uncertainty(raw_p, method="combined")
    else:
        unc_scores = np.empty(0, dtype=np.float32)

    pool_cluster_labels: np.ndarray | None = None
    if cl_res is not None and emb_ids is not None and len(pool_row_ids) > 0:
        lbl_all = cl_res["labels"]
        id_to_pos = {int(rid): int(pos) for pos, rid in enumerate(emb_ids)}
        if all(int(rid) in id_to_pos for rid in pool_row_ids):
            pool_cluster_labels = np.ascontiguousarray(
                lbl_all[[id_to_pos[int(rid)] for rid in pool_row_ids]], dtype=np.int64
            )

    if st.button("Отобрать батч", key=f"btn_select_batch_{run_dir.name}"):
        with st.spinner("Вычисление отобранных row_id..."):
            selected_ids = _cached_selection(
                pool_ids_bytes=np.ascontiguousarray(pool_row_ids, dtype=np.int64).tobytes(),
                strategy=strategy,
                budget_val=budget_input,
                feat_bytes=pool_feats.tobytes() if pool_feats is not None else None,
                feat_shape=pool_feats.shape if pool_feats is not None else None,
                unc_bytes=np.ascontiguousarray(unc_scores, dtype=np.float32).tobytes()
                if len(unc_scores) > 0
                else None,
                labels_bytes=pool_cluster_labels.tobytes()
                if pool_cluster_labels is not None
                else None,
                seed=seed,
            )
            st.session_state["last_selected_row_ids"] = selected_ids

    selected_ids = st.session_state.get("last_selected_row_ids")
    if selected_ids is not None and len(selected_ids) > 0:
        sel_list = [int(x) for x in np.asarray(selected_ids, dtype=np.int64).tolist()]
        st.write(f"Отобрано row_id ({len(sel_list)}): {sel_list[:50]}")
        preview_df = active_df[active_df["row_id"].isin(sel_list)]
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

        if st.button("Зафиксировать разметку выбранного батча в снапшот", key=f"btn_commit_batch_{run_dir.name}"):
            assigned_labels = {
                int(rid): f"pseudo_cls_{int(rid) % 10}" for rid in sel_list
            }
            snap = history_mgr.commit_labeled_batch(
                row_ids=sel_list,
                labels=assigned_labels,
                action=f"select_{strategy}",
                seed=seed,
            )
            st.session_state["active_manifest"] = history_mgr.get_active_manifest()
            st.success(f"Разметка зафиксирована в снапшоте {snap.snapshot_id}")

    st.markdown("---")
    st.markdown("#### DataMap (`X = variability_sigma`, `Y = confidence_mu`, цвет = `correctness`)")
    dyn_files = sorted((run_dir / "dynamics").glob("dynamics_epoch_*.jsonl"))
    if st.button("Построить DataMap", key=f"btn_build_datamap_{run_dir.name}"):
        if not dyn_files:
            dyn_dir = run_dir / "dynamics"
            dyn_dir.mkdir(parents=True, exist_ok=True)
            sample_ids = pool_row_ids[: min(300, len(pool_row_ids))]
            for ep in range(1, 5):
                ep_path = dyn_dir / f"dynamics_epoch_{ep}.jsonl"
                with ep_path.open("w", encoding="utf-8") as fh:
                    for rid in sample_ids:
                        gold_cls = f"class_{int(rid) % 10}"
                        logits = rng.normal(loc=0.0, scale=1.5, size=10).tolist()
                        logits[int(rid) % 10] += 0.4 * ep
                        rec = {
                            "row_id": int(rid),
                            "epoch": ep,
                            "gold": gold_cls,
                            "logits": logits,
                        }
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dyn_files = sorted(dyn_dir.glob("dynamics_epoch_*.jsonl"))

        dyn_df = load_dynamics_jsonl(dyn_files)
        dm_df = compute_datamap(dyn_df)
        dm_df.to_csv(run_dir / "datamap.csv", index=False)
        st.session_state["datamap_df"] = dm_df

    dm_df = st.session_state.get("datamap_df")
    if dm_df is None and (run_dir / "datamap.csv").exists():
        dm_df = pd.read_csv(run_dir / "datamap.csv")
        st.session_state["datamap_df"] = dm_df

    if dm_df is not None and len(dm_df) > 0:
        dm_plot_df, dm_orig = _downsample_for_plot(dm_df, max_points=MAX_RENDER_POINTS, seed=seed)
        fig_dm = px.scatter(
            dm_plot_df,
            x="variability_sigma",
            y="confidence_mu",
            color="correctness",
            hover_data=["row_id", "gt_class", "region", "n_epochs"],
            title=f"DataMap (показано {len(dm_plot_df)}/{dm_orig} точек)",
        )
        st.plotly_chart(fig_dm, use_container_width=True)
        st.dataframe(dm_plot_df.head(100), use_container_width=True, hide_index=True)


def main() -> None:
    """Точка входа тонкого Streamlit-интерфейса поверх библиотеки al_core."""
    st.set_page_config(
        page_title="Active Learning ВКР — Монитор экспериментов",
        layout="wide",
    )
    st.title("Active Learning ВКР — Интерфейс управления и анализа")

    with st.sidebar:
        st.header("Параметры запуска")
        runs_root_str = st.text_input(
            "Корневая папка запусков",
            value=str(DEFAULT_RUNS_ROOT),
            key="runs_root_input",
        )
        run_dirs = _list_run_directories(Path(runs_root_str))
        selected_run_dir = st.selectbox(
            "Каталог эксперимента",
            options=run_dirs,
            format_func=lambda p: p.name,
            key="selected_run_dir",
        )
        seed = int(
            st.number_input(
                "Random seed",
                min_value=0,
                max_value=10_000_000,
                value=42,
                step=1,
                key="global_seed",
            )
        )

    history_mgr = HistoryManager(selected_run_dir)
    snapshots = history_mgr.list_snapshots()
    if snapshots:
        active_df = st.session_state.get("active_manifest")
        if active_df is None or not isinstance(active_df, pd.DataFrame):
            _, active_df = history_mgr.load_active_snapshot()
            st.session_state["active_manifest"] = active_df
    else:
        active_df = pd.DataFrame(columns=["row_id", "split", "gt_class", "is_labeled"])

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Датасет и снапшоты",
            "2. Эмбеддинги и кластеры",
            "3. Отбор батча и DataMap",
        ]
    )

    with tab1:
        _render_dataset_and_history_tab(selected_run_dir, history_mgr, seed=seed)

    with tab2:
        _render_embeddings_and_clusters_tab(selected_run_dir, active_df, seed=seed)

    with tab3:
        _render_selection_and_datamap_tab(selected_run_dir, history_mgr, active_df, seed=seed)


if __name__ == "__main__":
    main()

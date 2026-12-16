# Система отбора примеров для активного обучения (Active Learning)

Продукт представлен в 2-х конфигурациях:
- `al_core/` — независимая библиотека. Подходит для запуска в исследовательских jupyter-блокнотах. Например, в Google Colab.
- `app_streamlit/` — тонкий веб-интерфейс на Streamlit + Plotly поверх `al_core`.

---

## Структура репозитория

```text
.
├── Dockerfile
├── docker-compose.yml
├── docker-compose.dev.yml
├── pyproject.toml
├── requirements.txt
├── README.md
├── al_core/
│   ├── __init__.py
│   ├── dataset.py
│   ├── device.py
│   ├── history.py
│   ├── embeddings.py
│   ├── dim_reduction.py
│   ├── clustering.py
│   ├── tuning.py
│   ├── selection.py
│   └── datamap.py
└── app_streamlit/
    └── app.py
```

---

## Локальная установка и запуск

### 1. Создание окружения и установка `al_core`

#### Linux / Windows CMD
```bash
python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e .
```
#### PowerShell
```bash
python -m venv .venv
source .venv\Scripts\activate.ps1

pip install --upgrade pip
pip install -e .
```


При необходимости установите дополнительные группы зависимостей из `pyproject.toml`:

```bash
# Энкодеры (PyTorch >= 2.6, TorchVision, Transformers, Ultralytics YOLO, HDBSCAN)
pip install -e ".[encoders]"

# Загрузка данных из облачных источников (S3 / Hugging Face datasets)
pip install -e ".[cloud]"

# Интерфейс Streamlit + Plotly
pip install -e ".[ui]"
```

Либо установите зависимости из `requirements.txt` (включая `ui` и `encoders`):

```bash
pip install -r requirements.txt
```

### 2. Запуск Streamlit-приложения

```bash
streamlit run app_streamlit/app.py
```

По умолчанию запуски сохраняются в каталоге `runs/` (отдельный подкаталог на каждый эксперимент, например `runs/exp_001_default/`).

---

## Запуск в Docker и работа с локальными датасетами (Windows / Linux)

В `Dockerfile` устанавливаются группы `.[ui,encoders]` с `torch>=2.6.0` и `torchvision>=0.21.0`.

По умолчанию используется PyTorch версия для CPU, через `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`).

### Сборка и запуск в `dev`-режиме

```bash
# Сборка под CPU (по умолчанию)
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build

# Сборка с CUDA-версией PyTorch (при наличии GPU и проброса устройств)
docker compose -f docker-compose.yml -f docker-compose.dev.yml build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

### Монтирование датасетов из Windows / Linux в контейнер

Поскольку приложение внутри контейнера работает в среде Linux, пути формата `D:\datasets\...` с Windows-хоста не существуют внутри контейнера напрямую. Смонтируйте каталог с датасетами через bind mount (например, в `/mnt/datasets` в `docker-compose.dev.yml`):

```yaml
services:
  al-web:
    volumes:
      - type: bind
        source: ./al_core
        target: /app/al_core
      - type: bind
        source: ./app_streamlit
        target: /app/app_streamlit
      - type: bind
        source: ./runs
        target: /app/runs
      - type: bind
        source: D:/datasets
        target: /mnt/datasets
```

После перезапуска контейнера в UI указывайте путь внутри контейнера — например `/mnt/datasets/<ваш_датасет>`.

---

## Запуск в Google Colab

В блокноте Google Colab установите библиотеку в editable-режиме (`pip install -e .`) и работайте с `al_core` напрямую без привязки к `/content` или `drive/MyDrive` внутри самой библиотеки:

```python
# 1. Переход в корень репозитория и установка al_core
!git clone https://github.com/Roooiz/msc-hybrid-al-cv.git
%cd /content/msc-hybrid-al-cv
!pip install -q -e ".[ui,encoders]"

# 2. Инициализация истории датасета и режима long_tail
from pathlib import Path
import pandas as pd
from al_core.history import HistoryManager

run_dir = Path("/content/runs/exp_colab_01")
history = HistoryManager(run_dir)

manifest_df = pd.DataFrame({
    "row_id": [0, 1, 2, 3, 4, 5],
    "split": ["train_pool", "train_pool", "train_pool", "train_pool", "val_fixed", "test_isolated"],
    "gt_class": ["cls_a", "cls_a", "cls_b", "cls_c", "cls_a", "cls_b"],
})

snap_init = history.init_from_manifest(manifest_df, seed=42, pool_mode="standard")
snap_lt = history.apply_long_tail(mu=0.5, seed=42, min_per_class=1)
print("Активный снапшот:", snap_lt.snapshot_id, "Размечено:", snap_lt.n_labeled)
```

Пример отбора батча по неопределённости, FPS-разнообразию и расчёта `DataMap` в Colab:

```python
import numpy as np
from al_core.strategy_orchestrator import compute_classification_uncertainty, select_batch
from al_core.datamap import compute_datamap, load_dynamics_jsonl

probs = np.array([
    [0.50, 0.50, 0.00],
    [0.95, 0.03, 0.02],
    [0.34, 0.33, 0.33],
    [0.80, 0.15, 0.05],
], dtype=np.float32)

unc = compute_classification_uncertainty(probs, method="combined")
pool_ids = np.array([10, 11, 12, 13], dtype=np.int64)
selected_ids = select_batch(
    pool_row_ids=pool_ids,
    budget=2,
    strategy="uncertainty",
    uncertainty_scores=unc,
    seed=42,
)
print("Отобранные row_id:", selected_ids.tolist())
```

Если нужно сохранить результаты на Google Диск после завершения шага в Colab:

```python
from google.colab import drive
import shutil

drive.mount("/content/drive")
shutil.copytree(
    "/content/runs/exp_colab_01",
    "/content/drive/MyDrive/al_thesis_runs/exp_colab_01",
    dirs_exist_ok=True,
)
```

---

## Основные модули `al_core`

| Модуль | Назначение |
| :--- | :--- |
| `al_core/dataset.py` | Рекурсивный поиск изображений без лимитов, определение сплитов (`train_pool`, `val_fixed`, `test_isolated`), извлечение меток/аннотаций для классификации и сегментации, подмешивание внешнего манифеста |
| `al_core/device.py` | Проверка доступности вычислительных устройств (`probe_devices`, `resolve_device`, `DeviceInfo`), контроль строгого режима (`strict`) и диагностика отката на `cpu` |
| `al_core/history.py` | Иммутабельные снапшоты состояния датасета (`snapshots/history_index.json`, `manifest_snapshot.csv`, `diff_events.jsonl`), режимы `standard` и `long_tail` (`mu`), фиксация разметки батчей |
| `al_core/embeddings.py` | Извлечение признаков через `DINOv2`, `CLIP` и `YOLO` (`yolo11n-cls.pt` и др.), пулинг 3D/4D тензоров в `(B, D)`, L2-нормализация, учёт устройства в сигнатуре и `embeddings_meta.json`, кэширование и выравнивание по `row_ids` |
| `al_core/dim_reduction.py` | Снижение размерности через `PCA` (с контролем доли объяснённой дисперсии) и проекции для визуализации с ограничением числа точек |
| `al_core/clustering.py` | Кластеризация (`K-Means`, `HDBSCAN` с контролем `noise_ratio` и фолбэком на `K-Means`), метрики (`silhouette`, `calinski_harabasz`, `davies_bouldin`) и ранжирование представителей |
| `al_core/tuning.py` | Подбор гиперпараметров кластеризации через `Optuna` (`TPESampler`) |
| `al_core/selection.py` | Разрешение бюджета (доля пула или фиксированный `TARGET_BATCH`), неопределённость для классификации и сегментации YOLO, `FPS` (`max-min`), `DataMix` и единый `select_batch` |
| `al_core/datamap.py` | Чтение `dynamics_epoch_*.jsonl` и расчёт `confidence_mu`, `variability_sigma` (`ddof=1`), `correctness` и областей `DataMap` |

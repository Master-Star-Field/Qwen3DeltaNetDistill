# Qwen3DeltaNetDistill

Проект для изучения слоёв памяти, которые можно использовать при будущей
дистилляции Qwen-подобных моделей. В репозитории есть потоковая реализация
девяти модификаций Gated DeltaNet, два контроля из трёх последовательных
блоков и стенд для обучения с нуля на задачах ассоциативной памяти.
Отдельный пакет `occ_distill` реализует инициализацию, обучение и оценку компрессии OCC-4B.

## Дистилляция OCC-4B

В `src/occ_distill/` перенесён полный pipeline: подготовка данных, структурная
инициализация трёх более узких Gated-DeltaNet блоков, обучение восьми независимых
замен, matching предсказаний, оценка и веб-трекер. Исходный пакет `occ` сохранён.

[Порядок запуска для агента](AGENTS.md#occ-4b-distillation-stages) ·
[Архитектура, формулы и артефакты](docs/distillation.md)

```bash
uv sync --locked --extra dev
uv run occ-distill --help
```

GPU-окружение устанавливается отдельно через `scripts/distillation/install.sh`.
Данные, веса, логи и результаты записываются в `OCC_DISTILL_WORKDIR`.
Бенчмарки проходят сначала для всех девяти моделей по очереди внутри каждого suite.
После всех scores latency сравнивает OCC и group 0.

## Установка и локальная проверка

Понадобятся Python 3.10+ и uv. Для GPU-прогона используйте окружение с
CUDA-совместимой сборкой PyTorch.

```bash
uv sync --locked --extra dev --extra ml --python 3.10
uv run ruff check .
uv run pytest -q
uv run python -m occ.evaluation.memory_experiment --help
```

Быстрая проверка на CPU выполняет один шаг обучения и маленькую оценку.
Для каждого запуска указывайте новый каталог результатов.

```bash
uv run python -m occ.evaluation.memory_experiment --smoke --device cpu --models tri6 stack3 --tasks mqar --steps 1 --batch 1 --eval-batches 1 --seeds 17 --output results/mqar-smoke
```

## Потоковый вызов слоя

```python
import torch

from occ.models.gated_delta import MemoryLayers

model = MemoryLayers("tri6", hidden=16, width=8)
tokens = torch.randn(2, 12, 16)  # batch × sequence × hidden
left, state = model(tokens[:, :6])
right, state = model(tokens[:, 6:], states=state)
output = torch.cat((left, right), dim=1)
```

Передавайте возвращённое состояние в следующий чанк той же последовательности.
Для нового независимого эпизода опускайте `states`. Булева маска `mask` формы
`[batch, sequence]` защищает состояние от обновления на padding.

| Семейство | Имена для `--models` |
| --- | --- |
| Адресация с causal convolution | `sparse6`, `tri6`, `tri_stackbytes` |
| Общая память с несколькими проходами | `wrr`, `ww`, `wwr` |
| Один проход с задержкой ключа | `sparse_lag`, `tri6_lag`, `tri3` |
| Три последовательных блока | `stack3`, `stack3_lag` |

[Как токен проходит через tri6](docs/tri6.md) · схема, адреса записи и чтения, формулы обновления памяти.

## Эксперименты

- `mqar`, `overwrite`, `graph`, `swaps` проверяют запоминание пар,
  перезапись, композицию по графу и выполнение обменов.
- `squad` оценивает попадание в предложение с ответом. При первом запуске
  данные SQuAD 1.1 и веса MiniLM скачиваются автоматически, если не заданы
  локальные пути `OCC_SQUAD_ROOT` и `OCC_ENCODER_PATH`.
- `hotpot` оценивает нахождение обоих размеченных предложений HotpotQA.
  Подготовьте данные командой
  `uv run --with pyarrow python scripts/stage_hotpot.py data/hotpot`,
  затем задайте `OCC_HOTPOT_ROOT` равным пути к этому каталогу.

Текстовые задачи используют замороженные эмбеддинги all-MiniLM-L6-v2.
Обучаемая часть каждой модели содержит около 5 млн параметров.

Для полноценного GPU-прогона задайте `COMET_MODE=online`, нужные
`COMET_WORKSPACE` и `COMET_PROJECT_NAME`. Ключ `COMET_API_KEY` передайте
через личное окружение. Например, на GPU-воркере:

```bash
uv run python -m occ.evaluation.memory_experiment --comet --device cuda --tasks mqar overwrite graph swaps squad --steps 400 --batch 8 --seeds 17 29 41 --output results/memory-main
uv run python -m occ.evaluation.memory_experiment --comet --device cuda --tasks hotpot --steps 400 --batch 8 --seeds 17 29 41 --output results/memory-hotpot
uv run python -m occ.evaluation.memory_table results/memory-main/metrics.jsonl results/memory-hotpot/metrics.jsonl > results/comparison.md
```

Для Cryri используйте [шаблон задания](cryri_runs/memory.yaml) и
[серверный профиль](docs/server-profile.example.md). Перед submit задайте
`OCC_CHECKOUT`, `OCC_COPY_ROOT`, `OCC_ARTIFACT_ROOT`, `OCC_TASKS`,
`OCC_STEPS` и `OCC_SEEDS`. На сервере проекта пути должны находиться внутри
`/home/jovyan/annenkov/tests`. При ограниченном доступе в интернет передайте
локальные пути к данным, модели и `OCC_WHEELHOUSE` в окружение контейнера.

[Протокол, метрики и бюджеты состояния](docs/memory-benchmarks.md) ·
[Правила запуска на сервере](docs/server.md)

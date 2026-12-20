# Стенд для исследования памяти

[К проекту](../README.md) · [Протокол измерений](memory-benchmarks.md)

Пакет `occ` обучает небольшие модели с нуля на задачах памяти. В нём девять модификаций Gated DeltaNet и два основных контрольных стека из трёх блоков и дополнительный стек с уменьшенным бюджетом. В `occ_distill` отдельно реализовано сжатие OCC-4B.

## Установка и локальная проверка

Понадобятся Python 3.10+ и uv. Для GPU-прогона используйте окружение с
CUDA-совместимой сборкой PyTorch.

```bash
uv sync --locked --extra dev --extra ml --python 3.10
uv run ruff check .
uv run pytest -q tests --ignore=tests/distillation --ignore=tests/candidate_b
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
| Три последовательных блока при половинном бюджете | `stack3_half` |

[Как токен проходит через tri6](tri6.md) · схема, адреса записи и чтения, формулы обновления памяти.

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
У стандартных вариантов около 5 млн обучаемых параметров.
Сравнение `--models stack3 stack3_half` включает дополнительный контроль с бюджетом
2,5 млн параметров. В нём ширина ключа и значения уменьшается с 22 до 11, а ширина
остаточного потока с 5 896 до 3 660. По умолчанию этот вариант отключён.
Для сценария `scripts/run_memory.sh` список передают через переменную окружения
`OCC_MODELS="stack3 stack3_half"`.

Для полноценного GPU-прогона задайте `COMET_MODE=online`, нужные
`COMET_WORKSPACE` и `COMET_PROJECT_NAME`. Ключ `COMET_API_KEY` передайте
через личное окружение. Например, на GPU-воркере:

```bash
uv run python -m occ.evaluation.memory_experiment --comet --device cuda --tasks mqar overwrite graph swaps squad --steps 400 --batch 8 --seeds 17 29 41 --output results/memory-main
uv run python -m occ.evaluation.memory_experiment --comet --device cuda --tasks hotpot --steps 400 --batch 8 --seeds 17 29 41 --output results/memory-hotpot
uv run python -m occ.evaluation.memory_table results/memory-main/metrics.jsonl results/memory-hotpot/metrics.jsonl > results/comparison.md
```

Для Cryri используйте [шаблон задания](../cryri_runs/memory.yaml) и
[серверный профиль](server-profile.example.md). Перед submit задайте
`OCC_CHECKOUT`, `OCC_COPY_ROOT`, `OCC_ARTIFACT_ROOT`, `OCC_TASKS`,
`OCC_STEPS` и `OCC_SEEDS`. Для этого профиля проверьте разрешённый каталог
в `scripts/run_memory.sh`. При ограниченном доступе в интернет передайте
локальные пути к данным, модели и `OCC_WHEELHOUSE` в окружение контейнера.

[Протокол, метрики и бюджеты состояния](memory-benchmarks.md) ·
[Правила запуска на сервере](server.md)

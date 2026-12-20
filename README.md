# Qwen3DeltaNetDistill

**Как уменьшить видеопамять и ускорить генерацию у агента, который пишет код и вызывает инструменты?**
Мы сжимаем [OCC-4B](https://huggingface.co/occ-ai/OCC-4B), дообученную версию Qwen3.5-4B.
В каждой группе из трёх слоёв памяти ученик использует общую основу и две поправки.
В репозитории есть код обучения, упаковки и проверки качества.

[**Скачать модели на Hugging Face**](https://huggingface.co/MasterGF64y5e6y/OCC-compact) ·
[**Сравнить на 15 тестах**](https://huggingface.co/MasterGF64y5e6y/OCC-compact/blob/main/evaluation/benchmarks.csv) ·
[Размер весов](https://huggingface.co/MasterGF64y5e6y/OCC-compact/blob/main/evaluation/weights.csv) ·
[Скорость и видеопамять на H100](https://huggingface.co/MasterGF64y5e6y/OCC-compact/blob/main/evaluation/inference.csv)

## Какую версию скачать

| Модель | Как она устроена | Как запустить из OCC-compact |
|---|---|---|
| **DeltaLoop** | Веса Loop и словаря хранятся в INT8, 56 матриц вне Loop в INT6. Готовые блоки истории запроса сжаты до INT8. | [`loop-60/`](https://huggingface.co/MasterGF64y5e6y/OCC-compact/tree/main/loop-60), `--variant 60` |
| **Loop GQA** | Несколько голов внимания читают общие ключи и значения. Проекции полного внимания и кэш остаются в BF16. | [Корень пакета](https://huggingface.co/MasterGF64y5e6y/OCC-compact/tree/main), `--variant 57` |

Имена `Loop-60` и `Loop-57` в CSV соответствуют DeltaLoop и Loop GQA.
Обе модели используют загрузчик из OCC-compact и ядра Triton. Для генерации достаточно
[инструкции на русском](https://huggingface.co/MasterGF64y5e6y/OCC-compact/blob/main/README.ru.md)
и одной из двух моделей. Обучающие данные и исходный учитель для этого не нужны.

## Как читать измерения

Если агент последовательно выбирает файл, правит его и разбирает результат тестов,
время ожидания модели складывается на каждом шаге. Для короткой команды важна задержка
до первого токена (TTFT), для длинной правки важна скорость последующей генерации.
Время работы инструментов в замеры модели не входит.

- **Качество.** Сравнивайте одну задачу на одинаковых примерах. Для вызовов функций
  смотрите BFCL-Python и BFCL-History. Для арифметики проверьте GSM8K и его контрольные выборки.
- **Память.** Файл весов, объём текстовых тензоров и пиковая память GPU измеряются отдельно.
  Пик также зависит от длины истории и числа одновременных запросов.
- **Скорость.** В [открытой таблице](https://huggingface.co/MasterGF64y5e6y/OCC-compact/blob/main/evaluation/inference.csv)
  три пары «размер батча × длина входа» — 1 × 512, 8 × 4 096 и 1 × 16 384.
  [Полная сетка](configs/distillation/joint_six.json) содержит 12 режимов.
  Для каждого режима сначала считаем изменение относительно OCC, затем берём медиану по режимам.

Чтобы пересчитать опубликованные метрики без GPU, скачайте только таблицы и их контрольные суммы.
Потребуются утилита `hf` из `huggingface_hub` и Python 3.10+.

```bash
hf download MasterGF64y5e6y/OCC-compact --revision 35ae035ae54deb25a7b8b8b57ef116c35b18bc3d \
  --include 'evaluation/*.csv' 'evaluation/SHA256SUMS' --local-dir artifacts/occ-compact
python scripts/distillation/release_metrics.py artifacts/occ-compact/evaluation
```

[Как устроена проверка таблиц](docs/deltaloop.md#проверка-открытых-таблиц)

## Как обучали Loop

```mermaid
flowchart LR
    X["Один и тот же текст"] --> T["OCC-4B<br/>веса зафиксированы"]
    X --> S["Loop<br/>8 групп вместе"]
    T --> H["После каждой тройки<br/>сравниваем активации"]
    S --> H
    T --> P["На каждой позиции<br/>сравниваем прогнозы"]
    S --> P
    H --> L["KL + 0,1 × NMSE"]
    P --> L
    L --> U["AdamW обновляет<br/>только ученика"]
    U -.-> S
```

В обеих конфигурациях с первого шага обучали всю сеть совместно. Для каждого запуска
заново брали исходные веса OCC. Последовательного дообучения одной версии на другой не было.

| Независимый запуск | Обучающих текстов и шагов | Токенов обучения | Текстов для проверки |
|---|---:|---:|---:|
| [Выборка для DeltaLoop](configs/distillation/loop_all.json) | 256 | 683 848 | 34 |
| [Полный корпус](configs/distillation/loop_full.json) | 8 202 | 9 223 234 | 144 |

[Алгоритм обучения, примеры расчёта памяти и упаковка](docs/deltaloop.md) ·
[Реализация обучения](src/occ_distill/training/loop_recovery.py) ·
[Экспорт весов](src/occ_distill/evaluation/full_w6_export.py)

## Что ещё проверяем

| Вопрос | Код и протокол |
|---|---|
| На какие матрицы выгоднее потратить дополнительные биты? | [OCC в GGUF, DeltaLoop и Candidate B](scripts/distillation/gguf_cv/README.md) |
| Что изменится, если хранить поправку в виде двух узких матриц? | [Candidate B и Step-LoRA](docs/candidate-b.md) |
| Когда можно пропустить часть вычислений без потери качества? | [B+ и обучение короткого пути](docs/candidate-b-plus.md) |
| Как перенести часть ранга между группами при том же размере весов? | [B+ и B-rank](docs/candidate-b-rank.md) |
| Как оценивали замену отдельных троек слоёв? | [Ранний протокол дистилляции](docs/distillation.md) |
| Какие операции запоминания умеет один слой? | [Стенд `occ` и примеры](docs/memory-layers.md) |

[Каталог профилей и конфигураций](docs/experiment-index.md) связывает команды с настройками.
[Хронология проекта](docs/source-history.md) показывает, как менялись исходники.
Проект разделяет опубликованные модели, проверочные эксперименты и планы обучения.
Наличие конфигурации само по себе не подтверждает результат.

## Проверка кода на CPU

Из корня репозитория в Bash с [uv](https://docs.astral.sh/uv/). Сеть нужна для установки
зависимостей. Тесты работают локально. Окружение для воспроизведения обучения отличается
от окружения для генерации из OCC-compact.

```bash
uv sync --locked --extra dev --python 3.10
uv pip install --torch-backend cpu -r requirements/candidate-b-prepare.txt \
  PyYAML==6.0.4 datasets==5.2.0 accelerate==1.15.0
export CUDA_VISIBLE_DEVICES="" OCC_DISTILL_GPU_TESTS=0 COMET_MODE=disabled
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync occ-distill --help
```

Для повторения обучения нужны соответствующие снимки данных, версии учителя,
окружение GPU и отдельный рабочий каталог. Весов, приватных входов, журналов и ключей в Git нет.
См. [подготовку запуска](docs/server.md) и [проверки CI](.github/workflows/checks.yml).

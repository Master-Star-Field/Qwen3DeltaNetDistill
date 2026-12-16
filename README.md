# Qwen3DeltaNetDistill

Проект для изучения слоёв памяти, которые можно использовать при будущей
дистилляции Qwen-подобных моделей. В репозитории есть потоковая реализация
девяти модификаций Gated DeltaNet, два контроля из трёх последовательных
блоков и стенд для обучения с нуля на задачах ассоциативной памяти.
Отдельный пакет `occ_distill` реализует инициализацию, обучение и оценку компрессии OCC-4B.

## Последовательная пара №107 и №108

[Порядок запуска и проверки](docs/candidate-b-rank.md) ·
[Настройки перераспределения рангов](configs/distillation/candidate_b_rank.json)

На одной выделенной карте сначала выполняется B+ с фиксированными рангами,
затем B-rank с новой инициализацией и тем же бюджетом тензоров. №108 берёт
из №107 только данные измерений на обучающем корпусе и сведения для проверки
их происхождения. Для каждого запуска предусмотрены собственные финальные
веса, роутер, бенчмарки и эксперимент Comet.

## Вариант B+ · позднее включение пропусков

[Порядок проверки и запуска](docs/candidate-b-plus.md) ·
[Настройки №107](configs/distillation/candidate_b_plus.json) ·
[Профиль одной GPU](cryri_runs/candidate_b_plus.yaml)

Первые 1 600 шагов ученик проходит полную глубину. На шагах 1 601–8 000
он дополнительно учится восстанавливать пропущенный проход. Проверенные ответы
защищают ученика от копирования слабых подсказок. На dev одну и ту же маску
проверяем с восстановлением и без него. Веса сохраняются один раз в конце.
Вариант включается флагом `--b-plus`. Качество предстоит измерить.

## Вариант B · дистилляция всей OCC-4B

[Пошаговая инструкция](docs/candidate-b.md) · [Конфигурация](configs/distillation/candidate_b.json) ·
[Профиль Cryri](cryri_runs/candidate_b.yaml) · [Каталог всех экспериментов](docs/experiment-index.md)

В каждой из восьми групп три Gated DeltaNet используют общие крупные матрицы.
У второго и третьего проходов есть собственные низкоранговые поправки Step-LoRA.
Ученик с первого шага обучается на полной и укороченной траекториях.
После обучения роутер выбирает от 21 до 24 проходов на запрос.
Контроль с 24 проходами использует те же веса и те же задания.

| Параметр | Вариант B |
|---|---|
| Имя профиля | `annekov_sid_noise_test_106` |
| Бюджет | 8 000 шагов, до 32 768 000 токенов, 7 доменов |
| Ранги QKV / Z / O и FFN gate / up / down | 128 / 64 / 256 и 128 / 256 / 256 |
| Расчёт для весов текстовой модели с роутером | 5 168 483 380 байт BF16, 2 631 134 260 байт после упаковки |
| Оборудование для обучения | одна выделенная A100 или H100 на 80 ГБ |
| Проверка качества | 15 метрик, дополнительно BoolQ и CommonsenseQA |

### Быстрая проверка без GPU и внешних сервисов

Из корня репозитория в Bash с Python 3.10 создайте отдельное окружение.
Для установки зависимостей нужен доступ к индексу пакетов. Сами тесты работают локально.

```bash
python3.10 -m venv .venv-b
source .venv-b/bin/activate
python -m pip install -r requirements/candidate-b-prepare.txt
export PYTHONPATH="$PWD/src"
export CUDA_VISIBLE_DEVICES="" OCC_DISTILL_GPU_TESTS=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 COMET_MODE=disabled
python -m ruff check .
python -m pytest -q tests/candidate_b
python -m occ_distill.candidate_b.worker --help
```

Для реального прогона нужны закрытые входы, проверенный снимок учителя,
окружение Linux с CUDA и свежее подтверждение назначения GPU.
[Подготовка пакета и запуск](docs/candidate-b.md#запуск-на-выделенной-ноде)
описаны отдельно. Профиль YAML запрашивает полный цикл, Bash-скрипт
без аргументов выполняет только проверку файлов. Git не содержит корпусы,
эталонные ответы, рабочие ключи, веса или результаты.

## Исходный протокол дистилляции отдельных групп

Пакет `src/occ_distill/` поддерживает подготовку данных, структурную
инициализацию трёх более узких блоков Gated DeltaNet, обучение восьми независимых
замен, согласование предсказаний, оценку и веб-трекер. Исходный пакет `occ` сохранён.

[Порядок запуска для агента](AGENTS.md#occ-4b-distillation-stages) ·
[Архитектура, формулы и артефакты](docs/distillation.md)

```bash
uv sync --locked --extra dev
uv run occ-distill --help
```

GPU-окружение устанавливается отдельно через `scripts/distillation/install.sh`.
Данные, веса, логи и результаты записываются в `OCC_DISTILL_WORKDIR`.
В этом протоколе каждый набор заданий последовательно проходит на девяти моделях.
Затем измеряется задержка для OCC и замены группы 0.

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
`OCC_STEPS` и `OCC_SEEDS`. Для этого профиля проверьте разрешённый каталог
в `scripts/run_memory.sh`. При ограниченном доступе в интернет передайте
локальные пути к данным, модели и `OCC_WHEELHOUSE` в окружение контейнера.

[Протокол, метрики и бюджеты состояния](docs/memory-benchmarks.md) ·
[Правила запуска на сервере](docs/server.md)

# Qwen3DeltaNetDistill

Каркас Python ML-проекта в локальной директории `OCC` для будущих экспериментов
по дистилляции Qwen3 / DeltaNet. Архитектура, teacher/student, данные и loss пока
не выбраны. Обучение и загрузка моделей намеренно ещё не реализованы.

## Быстрый старт

```bash
uv sync --extra dev --python 3.10
uv run occ --config configs/smoke.json --dry-run
uv run ruff check .
uv run pytest
```

Dry-run проверяет конфигурацию и печатает план без GPU, загрузки данных,
создания результатов или подключения к Comet. Запуск без `--dry-run`
завершается ошибкой до реализации обучения.

## Структура

```text
configs/              # конфигурации экспериментов
cryri_runs/           # будущие задания Cryri, после серверного preflight
docs/                 # правила сервера и описание структуры
src/occ/
  cli.py              # точка входа и dry-run
  config.py           # чтение и валидация конфигурации
  data/               # будущие датасеты, токенизация, collator
  models/             # будущие teacher/student и адаптеры
  training/           # будущие loss, trainer, checkpoints
  evaluation/         # будущие метрики и оценка
tests/                # проверки конфигурации и CLI
data/                 # локальные данные, исключены из Git
results/              # локальные артефакты, исключены из Git
notebooks/            # исследовательские блокноты
```

ML-зависимости устанавливаются отдельно: `uv sync --extra dev --extra ml`.
Перед реальным запуском необходимо выбрать совместимые версии Torch,
Transformers и CUDA и обновить lock-файл в целевом окружении. Текущий lock
предназначен для каркаса и CPU-проверок, а не для готового GPU-эксперимента.

Правила серверных запусков: [docs/server.md](docs/server.md).
Личный профиль: [docs/server-profile.example.md](docs/server-profile.example.md).

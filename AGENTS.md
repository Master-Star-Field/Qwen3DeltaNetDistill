# Правила работы с OCC

- Сохранять конфигурации и научные решения явно; не выбирать архитектуру,
  teacher/student, loss, данные или бюджет обучения по названию репозитория.
- Перед серверными действиями читать `docs/server.md` и личный, исключённый
  из Git `.codex-local/AGENTS.local.md`. Без подтверждённых путей и назначения
  Comet допустимы только локальные проверки и подготовка.
- Login-нода не предназначена для обучения; GPU-вычисления идут через Cryri.
- Не хранить ключи, личные серверные адреса, данные, веса и результаты в Git.
- Не изменять чужие каталоги, задания и снимки `.cryri`; не останавливать
  процессы без явного разрешения пользователя на конкретный процесс.
- Реальные эксперименты требуют online Comet и локальные артефакты с SHA256.
  Автотесты и dry-run не подключаются к внешним системам.
- Перед публикацией проверять staged diff; изменения кода проверять Ruff
  и подходящими тестами. Запуск команды не равен успешному завершению.
- Коммиты и push выполнять только от имени создателя репозитория
  `Master-Star-Field`. Перед коммитом проверять эффективные `GIT_AUTHOR_IDENT`
  и `GIT_COMMITTER_IDENT`: оба должны использовать имя `Master-Star-Field`
  и адрес `113855899+Master-Star-Field@users.noreply.github.com`.
  Для push проверять, что используемые учётные данные GitHub принадлежат
  `Master-Star-Field`. При несовпадении приостановить соответствующую операцию.
- Для процессов, требующих наблюдения, применять навык `watch-processes`;
  не создавать постоянные watchers и не включать chat notifications без запроса.

# OCC-4B distillation stages

The `occ_distill` package implements the fixed OCC-4B compression protocol.
Preserve the existing `occ` package for the memory-layer experiments.
Read `docs/distillation.md` for the architecture, objectives and artifact layout.
Source revisions and evaluation IDs live in `configs/distillation/`.
Follow the server ownership, Cryri and online Comet rules above when running on the shared cluster.
Use the explicitly authorized execution profile when the user supplies a separate GPU worker.

## Local development

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run occ-distill --help
```

The CPU test suite skips the GPU checks. GPU checks load the full teacher and run only when
`OCC_DISTILL_GPU_TESTS=1`. Keep new Python code under the existing Ruff formatter.
The distillation Ruff configuration additionally sorts imports by length within groups.
Use meaningful blank lines and keep editable code lines within 180 characters.

## Worker environment

Run from the repository root on the approved GPU worker. Set one absolute artifact directory
and reuse it in every process. Allocate a distinct directory for a new experiment.

```bash
export OCC_DISTILL_WORKDIR="$PWD/artifacts/occ-main"
export HF_HOME="$OCC_DISTILL_WORKDIR/hf-cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash scripts/distillation/install.sh
source .venv-distill/bin/activate
hf auth login
occ-distill verify-environment
```

The installer targets Linux, Python 3.12 and PyTorch 2.9.1 with CUDA 12.8.
The full workload targets an H200 with approximately 140 GiB of VRAM and 400 GB of disk.
Use the worker's private environment for `COMET_API_KEY`, `COMET_WORKSPACE` and
`COMET_PROJECT_NAME`, with `COMET_MODE=online`. Confirm the intended project before starting.
Comet logging is required by this repository for real experiment stages.
The CLI writes stage logs under `$OCC_DISTILL_WORKDIR/logs/`.

## 1. Download and prepare training data

```bash
occ-distill fetch
occ-distill prepare-data
```

Success artifacts are `runs/model-path.txt`, `runs/fetch.complete`, `data/manifest.json`
and `runs/prepare.complete`. Check 8M training tokens, 128K validation tokens, 128K held-out
tokens, 32K calibration tokens and 1M prediction-matching tokens. Check the 40/30/20/10 shares.
Source download uses the first 50,000 rows per component at the pinned revision.
A source-pool shortfall is an error requiring a protocol decision.

## 2. Check kernels and initialize all eight replacements

```bash
OCC_DISTILL_GPU_TESTS=1 python -m pytest -q tests/distillation/gpu/test_gpu.py
occ-distill --comet initialize
OCC_DISTILL_GPU_TESTS=1 python -m pytest -q tests/distillation/gpu/test_prediction.py
```

Initialization collects 32K-token calibration statistics, selects coupled Q/K, value and FFN
channels, and fits output projections progressively using actual preceding student outputs.
Expect `runs/channel-selection.json`, `checkpoints/initialized/READY` and
`runs/current/validation-initialized.json`. The GPU checks verify native agreement, replay,
finite gradients, teacher immutability, prediction positions and the frozen suffix backward pass.

## 3. Train hidden reconstruction

```bash
occ-distill --comet train
```

One teacher pass feeds all eight independent students. Every real token contributes.
Carry numerical state across 2,048-token chunks and detach gradients between chunks.
Update weights after the complete conversation minibatch.
Expect `checkpoints/local-complete/READY`, `validation-local-halfway.json` and
`validation-local-complete.json` under `runs/current/`.
Re-running the command resumes `checkpoints/latest.json` at a saved minibatch boundary.
An explicit checkpoint can be selected with `train --resume /absolute/checkpoint/directory`.

## 4. Match full-model predictions

```bash
occ-distill --comet match-predictions
```

Use the completed reconstruction checkpoint. Each group receives 1M training tokens while
inserted in OCC, with the remaining weights frozen. Expect eight
`runs/current/prediction-validation-<group>.json` files and the final checkpoint
`checkpoints/prediction-group-7-complete/READY`. This checkpoint stores all eight replacements.
The stage also saves bounded recurrent-state diagnostics.
Resumption restarts an interrupted group from the last completed group milestone.

## 5. Prepare and validate the benchmark harness

```bash
occ-distill fetch-vendors
occ-distill prepare-eval
OCC_DISTILL_GPU_TESTS=1 python -m pytest -q \
  tests/distillation/gpu/test_eval_engine.py \
  tests/distillation/gpu/test_eval_integration.py
```

Expect `runs/vendor-manifest.json`, `data/evaluation/prepared.json`,
`runs/evaluation/engine-checks.json` and `runs/evaluation/integration-checks.json`.
`fetch-vendors` checks out pinned BFCL, RULER, tinyBenchmarks and BrowseComp-Plus sources.
It resolves the RULER Git LFS word list and fetches the complete essay corpus.
For exact replay of a previous run, restore its benchmark inputs or pass
`fetch-vendors --ruler-essays /absolute/path/PaulGrahamEssays.json`.

## 6. Score OCC and every placement, then measure latency

```bash
occ-distill --comet evaluate
occ-distill --comet latency --models OCC,0
```

Keep the benchmark-first order: all six tinyBenchmarks for every model, RULER for every model,
then BFCL, BFCL Memory and BrowseComp-Plus. The default CLI preserves that order.
Use the published completion prompts for all tinyBenchmarks.
The RULER wrapper retains its official answer prefix in OCC's assistant turn.
For a targeted resume, `evaluate --suites bfcl --models OCC,0,1,2,3,4,5,6,7` is available.
The final comparison requires all nine models and all five suite groups.

Scores go to `runs/evaluation/<model>/<benchmark>.json`, with raw episode records and a shared
`summary.json`. The required total is 9,000 scored items. BFCL Memory also executes all 37
prerequisite conversations per model. Keep `memory-state` when restoring an interrupted run.
BrowseComp-Plus reports the recorded BM25 protocol's exact-match score. Human answer-alias
adjudication remains a separate manual stage.

The latency command verifies every model/suite result before timing. It accepts OCC and group 0
only and writes `runs/evaluation/latency.json`. Run timing while the GPU is reserved for it.
The default workload uses batches 1/8/32, four prompt lengths and five repetitions.

## 7. Tracker and verified backups

Run the tracker in a separate worker terminal or the approved job/service manager:

```bash
occ-distill tracker --port 18080
```

Forward port 18080 through the worker's approved SSH connection, then open
`http://localhost:18080`. Keep `OCC_DISTILL_WORKDIR` identical to the training/evaluation worker.
The UI shows validation loss, per-model benchmark progress, benchmark-specific scores,
red/green changes, latency and backup receipts.

Configure `OCC_DISTILL_BACKUP_REMOTE` as a run-specific rclone destination.
Configure `OCC_DISTILL_RCLONE_CONFIG` only when using a nondefault private config file.
These values belong to the local worker profile. Start each worker explicitly:

```bash
occ-distill backup --scope checkpoints
occ-distill backup --scope evaluation
```

Use separate terminals or the approved service manager for those two long-running commands.
For a final synchronous copy, run `occ-distill backup --once`.
Verify `UPLOADED.json` in milestone directories and `runs/evaluation/backup.json`.
The backup process writes these receipts after `rclone check` succeeds.

## Handoff and completion

Preserve checkpoints, formatted token data, retained indices, configuration, environment freeze,
validation, benchmark records, provenance, SHA256 manifests and verified backup receipts.
A copied run needs `fetch` on the new host to refresh its local teacher path.
Use `--resume` for an explicitly restored checkpoint. Keep prepared benchmark inputs to reproduce
identical RULER examples. Read completion artifacts and test results before claiming a stage
finished. Changes to implementation or evaluation settings belong in a fresh comparison directory.

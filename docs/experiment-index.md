# Профили экспериментов OCC

[README](../README.md) · [Полный цикл для B](candidate-b.md) · [Исходные этапы](distillation.md)

Здесь собраны 117 профилей Cryri из этой ветки. Строка таблицы описывает команду
на вычислительной ноде. Наличие файла не подтверждает отправку, статус или результат.
Номер в первом столбце взят из `description`. Для двух исторических профилей с номером
70 сверяйте также имя YAML, конфигурацию и SHA256. При повторном запуске сохраняйте
новый каталог и отдельную квитанцию. Номера в очереди и облачные UUID выдаёт планировщик.

Вне таблиц Cryri идут [проверки точности GGUF](../scripts/distillation/gguf_cv/README.md).
Для опубликованных [Loop GQA и DeltaLoop](deltaloop.md) здесь используются имена
`cache_batched` и `joint_six`. [Веса и таблицы сравнения](https://huggingface.co/MasterGF64y5e6y/OCC-compact)
доступны отдельно. Внешние названия `Loop-57` и `Loop-60` сохранены в пакете и CSV.

## Как выбрать профиль

- Для B подготовьте [снимок](candidate-b.md) и [профиль B](../cryri_runs/candidate_b.yaml).
  Для [B+](candidate-b-plus.md) есть отдельный [профиль №107](../cryri_runs/candidate_b_plus.yaml).
  В обоих случаях проверяется допуск по пользователю и ноде.
- Для реконструкции одной группы служат `distill_*`. Этапы дистилляции всей сети
  начинаются с `recover_*`. Исходные запуски зависят от данных и конфигураций своей серии.
- В опытах №57 и №60 использовались команды переноса и проверки сохранённых весов.
  В №77–79 сравнение разбито на базовые метрики, задачи рассуждения и агентские задания.
- №80–94 охватывают ранг, общую память, пропуски проходов и дообучение.
  №95–105 вызывают `run_elastic_suite.sh` с номером конфигурации.

## Перед повторением исторического опыта

1. Откройте YAML и связанный скрипт. Проверьте `OCC_DISTILL_WORKDIR`,
   `OCC_ALLOWED_ROOT`, `OCC_CHECKOUT` и переменные этого профиля. В старых скриптах
   `OCC_DISTILL_WORKDIR` может обозначать каталог серии или каталог опыта.
   Проверьте исходные чекпоинты, снапшот OCC, окружение и пути до выдачи ресурсов.
   Ссылка на JSON приведена, когда файл имеет такое же имя. Параметры также могут
   передаваться аргументом, переменной или копироваться из предыдущей серии.
2. Обеспечьте изоляцию входов и свободное место, пройдите проверку личной квоты,
   резервов и пересечений очередей на всех нодах. Для старых профилей используйте
   внешний контроль допуска и повторную проверку при назначении GPU.
   Не запускайте последовательность команд из таблицы целиком.
3. Для одного согласованного профиля используйте `cr submit cryri_runs/<имя>.yaml -y`
   в проверенной среде с online Comet. Ключ передаётся через окружение.
   Проверьте статус через `cr status "$JOB"` и сопоставьте ID задачи с рабочей нодой.
   Критерии завершения задаёт конкретный скрипт. У старых сценариев нет общего
   флага `--check-inputs` или `--resume`.

## Исходные протоколы

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| — | [distill_sparse_lag](../cryri_runs/distill_sparse_lag.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_sparse6](../cryri_runs/distill_sparse6.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_tri_stackbytes](../cryri_runs/distill_tri_stackbytes.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_tri3](../cryri_runs/distill_tri3.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_tri6_lag](../cryri_runs/distill_tri6_lag.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_tri6](../cryri_runs/distill_tri6.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_wrr](../cryri_runs/distill_wrr.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_ww](../cryri_runs/distill_ww.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [distill_wwr](../cryri_runs/distill_wwr.yaml) | — | [`bash scripts/distillation/run_full_width.sh`](../scripts/distillation/run_full_width.sh) |
| — | [evaluate_drop_groups](../cryri_runs/evaluate_drop_groups.yaml) | — | [`bash scripts/distillation/evaluate_drop_groups.sh`](../scripts/distillation/evaluate_drop_groups.sh) |
| — | [evaluate_tri6_lag](../cryri_runs/evaluate_tri6_lag.yaml) | — | [`bash scripts/distillation/evaluate_tri6_lag.sh`](../scripts/distillation/evaluate_tri6_lag.sh) |
| — | [memory](../cryri_runs/memory.yaml) | — | [`bash scripts/run_memory.sh`](../scripts/run_memory.sh) |
| — | [recover_tri6_lag_full_corpus](../cryri_runs/recover_tri6_lag_full_corpus.yaml) | — | [`bash scripts/distillation/recover_tri6_lag_full_corpus.sh`](../scripts/distillation/recover_tri6_lag_full_corpus.sh) |
| — | [recover_tri6_lag_hybrid](../cryri_runs/recover_tri6_lag_hybrid.yaml) | — | [`bash scripts/distillation/recover_tri6_lag_hybrid.sh`](../scripts/distillation/recover_tri6_lag_hybrid.sh) |
| — | [recover_tri6_lag_network](../cryri_runs/recover_tri6_lag_network.yaml) | — | [`bash scripts/distillation/recover_tri6_lag_network.sh`](../scripts/distillation/recover_tri6_lag_network.sh) |
| — | [recover_wrr_hybrid](../cryri_runs/recover_wrr_hybrid.yaml) | — | [`bash scripts/distillation/recover_wrr_hybrid.sh`](../scripts/distillation/recover_wrr_hybrid.sh) |
| — | [recover_wrr_pilot](../cryri_runs/recover_wrr_pilot.yaml) | — | [`bash scripts/distillation/recover_wrr_pilot.sh`](../scripts/distillation/recover_wrr_pilot.sh) |
| — | [wrr_rollout_readiness](../cryri_runs/wrr_rollout_readiness.yaml) | — | [`bash scripts/distillation/run_wrr_rollout_readiness.sh`](../scripts/distillation/run_wrr_rollout_readiness.sh) |

## Переход к Loop, сигналы обучения и оценка

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 4 | [recover_wrr_long_gradient](../cryri_runs/recover_wrr_long_gradient.yaml) | — | [`bash scripts/distillation/recover_wrr_pilot.sh`](../scripts/distillation/recover_wrr_pilot.sh) |
| 5 | [relaxed_loop_delta](../cryri_runs/relaxed_loop_delta.yaml) | [параметры](../configs/distillation/relaxed_loop_delta.json) | [`bash scripts/distillation/run_relaxed_loop.sh`](../scripts/distillation/run_relaxed_loop.sh) |
| 6 | [wrr_grpo](../cryri_runs/wrr_grpo.yaml) | [параметры](../configs/distillation/wrr_grpo.json) | [`bash scripts/distillation/run_wrr_grpo.sh`](../scripts/distillation/run_wrr_grpo.sh) |
| 7 | [paired_reasoning](../cryri_runs/paired_reasoning.yaml) | [параметры](../configs/distillation/paired_reasoning.json) | [`bash scripts/distillation/run_paired_reasoning.sh`](../scripts/distillation/run_paired_reasoning.sh) |
| 8 | [loop_timing](../cryri_runs/loop_timing.yaml) | [параметры](../configs/distillation/loop_timing.json) | [`bash scripts/distillation/run_loop_timing.sh`](../scripts/distillation/run_loop_timing.sh) |
| 9 | [loop_grpo](../cryri_runs/loop_grpo.yaml) | [параметры](../configs/distillation/loop_grpo.json) | [`bash scripts/distillation/run_loop_grpo.sh`](../scripts/distillation/run_loop_grpo.sh) |
| 10 | [wrr_branch](../cryri_runs/wrr_branch.yaml) | [параметры](../configs/distillation/wrr_branch.json) | [`bash scripts/distillation/run_wrr_grpo.sh wrr_branch`](../scripts/distillation/run_wrr_grpo.sh) |
| 11 | [generated_reasoning](../cryri_runs/generated_reasoning.yaml) | [параметры](../configs/distillation/generated_reasoning.json) | [`bash scripts/distillation/run_generated_reasoning.sh`](../scripts/distillation/run_generated_reasoning.sh) |
| 12 | [question_effect](../cryri_runs/question_effect.yaml) | [параметры](../configs/distillation/question_effect.json) | [`bash scripts/distillation/run_question_effect.sh`](../scripts/distillation/run_question_effect.sh) |
| 13 | [partition_probe](../cryri_runs/partition_probe.yaml) | [параметры](../configs/distillation/partition_probe.json) | [`bash scripts/distillation/run_partition_probe.sh`](../scripts/distillation/run_partition_probe.sh) |
| 14 | [answer_budget](../cryri_runs/answer_budget.yaml) | [параметры](../configs/distillation/answer_budget.json) | [`bash scripts/distillation/run_answer_budget.sh`](../scripts/distillation/run_answer_budget.sh) |
| 15 | [wrr_warm](../cryri_runs/wrr_warm.yaml) | [параметры](../configs/distillation/wrr_warm.json) | [`bash scripts/distillation/run_wrr_grpo.sh wrr_warm`](../scripts/distillation/run_wrr_grpo.sh) |
| 16 | [paired_transfer](../cryri_runs/paired_transfer.yaml) | [параметры](../configs/distillation/paired_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh`](../scripts/distillation/run_paired_transfer.sh) |
| 18 | [loop_formula](../cryri_runs/loop_formula.yaml) | [параметры](../configs/distillation/loop_formula.json) | [`bash scripts/distillation/run_loop_grpo.sh loop_formula`](../scripts/distillation/run_loop_grpo.sh) |
| 19 | [open_truth](../cryri_runs/open_truth.yaml) | [параметры](../configs/distillation/open_truth.json) | [`bash scripts/distillation/run_open_truth.sh`](../scripts/distillation/run_open_truth.sh) |
| 20 | [condition_transfer](../cryri_runs/condition_transfer.yaml) | [параметры](../configs/distillation/condition_transfer.json) | [`bash scripts/distillation/run_condition_transfer.sh`](../scripts/distillation/run_condition_transfer.sh) |
| 21 | [core_transfer](../cryri_runs/core_transfer.yaml) | [параметры](../configs/distillation/core_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh core_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 22 | [loop_uniform](../cryri_runs/loop_uniform.yaml) | [параметры](../configs/distillation/loop_uniform.json) | [`bash scripts/distillation/run_loop_grpo.sh loop_uniform`](../scripts/distillation/run_loop_grpo.sh) |
| 23 | [loop_margin](../cryri_runs/loop_margin.yaml) | [параметры](../configs/distillation/loop_margin.json) | [`bash scripts/distillation/run_loop_grpo.sh loop_margin`](../scripts/distillation/run_loop_grpo.sh) |
| 24 | [evidence_routes](../cryri_runs/evidence_routes.yaml) | [параметры](../configs/distillation/evidence_routes.json) | [`bash scripts/distillation/run_evidence_routes.sh`](../scripts/distillation/run_evidence_routes.sh) |
| 25 | [depth_bridge](../cryri_runs/depth_bridge.yaml) | [параметры](../configs/distillation/depth_bridge.json) | [`bash scripts/distillation/run_depth_bridge.sh`](../scripts/distillation/run_depth_bridge.sh) |

## Перенос, память и проверки обобщения

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 26 | [loop_all](../cryri_runs/loop_all.yaml) | [параметры](../configs/distillation/loop_all.json) | [`bash scripts/distillation/run_relaxed_loop.sh`](../scripts/distillation/run_relaxed_loop.sh) |
| 27 | [compiled_transfer](../cryri_runs/compiled_transfer.yaml) | [параметры](../configs/distillation/compiled_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh compiled_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 28 | [trace_transfer](../cryri_runs/trace_transfer.yaml) | [параметры](../configs/distillation/trace_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh trace_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 29 | [compiled_all](../cryri_runs/compiled_all.yaml) | [параметры](../configs/distillation/compiled_all.json) | [`bash scripts/distillation/run_paired_transfer.sh compiled_all`](../scripts/distillation/run_paired_transfer.sh) |
| 30 | [loop_full](../cryri_runs/loop_full.yaml) | [параметры](../configs/distillation/loop_full.json) | [`bash scripts/distillation/run_relaxed_loop.sh`](../scripts/distillation/run_relaxed_loop.sh) |
| 31 | [loop_contrast](../cryri_runs/loop_contrast.yaml) | [параметры](../configs/distillation/loop_contrast.json) | [`bash scripts/distillation/run_loop_grpo.sh loop_contrast`](../scripts/distillation/run_loop_grpo.sh) |
| 32 | [partition_transfer](../cryri_runs/partition_transfer.yaml) | [параметры](../configs/distillation/partition_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh partition_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 33 | [partition_all](../cryri_runs/partition_all.yaml) | [параметры](../configs/distillation/partition_all.json) | [`bash scripts/distillation/run_paired_transfer.sh partition_all`](../scripts/distillation/run_paired_transfer.sh) |
| 34 | [lowbit_transfer](../cryri_runs/lowbit_transfer.yaml) | [параметры](../configs/distillation/lowbit_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh lowbit_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 35 | [kv_probe](../cryri_runs/kv_probe.yaml) | [параметры](../configs/distillation/kv_probe.json) | [`bash scripts/distillation/run_kv_probe.sh`](../scripts/distillation/run_kv_probe.sh) |
| 36 | [group_probe](../cryri_runs/group_probe.yaml) | [параметры](../configs/distillation/group_probe.json) | [`bash scripts/distillation/run_group_probe.sh`](../scripts/distillation/run_group_probe.sh) |
| 37 | [prefix_coverage](../cryri_runs/prefix_coverage.yaml) | [параметры](../configs/distillation/prefix_coverage.json) | [`bash scripts/distillation/run_paired_transfer.sh prefix_coverage`](../scripts/distillation/run_paired_transfer.sh) |
| 38 | [matched_coverage](../cryri_runs/matched_coverage.yaml) | [параметры](../configs/distillation/matched_coverage.json) | [`bash scripts/distillation/run_paired_transfer.sh matched_coverage`](../scripts/distillation/run_paired_transfer.sh) |
| 39 | [fold_probe](../cryri_runs/fold_probe.yaml) | [параметры](../configs/distillation/fold_probe.json) | [`bash scripts/distillation/run_fold_probe.sh`](../scripts/distillation/run_fold_probe.sh) |
| 40 | [tie_probe](../cryri_runs/tie_probe.yaml) | [параметры](../configs/distillation/tie_probe.json) | [`bash scripts/distillation/run_tie_probe.sh`](../scripts/distillation/run_tie_probe.sh) |
| 41 | [ruler_extension](../cryri_runs/ruler_extension.yaml) | [параметры](../configs/distillation/ruler_extension.json) | [`bash scripts/distillation/run_ruler_extension.sh`](../scripts/distillation/run_ruler_extension.sh) |
| 42 | [unseen_probe](../cryri_runs/unseen_probe.yaml) | [параметры](../configs/distillation/unseen_probe.json) | [`bash scripts/distillation/run_unseen_probe.sh`](../scripts/distillation/run_unseen_probe.sh) |
| 43 | [lowbit_all](../cryri_runs/lowbit_all.yaml) | [параметры](../configs/distillation/lowbit_all.json) | [`bash scripts/distillation/run_paired_transfer.sh lowbit_all`](../scripts/distillation/run_paired_transfer.sh) |
| 44 | [vocab_transfer](../cryri_runs/vocab_transfer.yaml) | [параметры](../configs/distillation/vocab_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh vocab_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 45 | [shared_transfer](../cryri_runs/shared_transfer.yaml) | [параметры](../configs/distillation/shared_transfer.json) | [`bash scripts/distillation/run_paired_transfer.sh shared_transfer`](../scripts/distillation/run_paired_transfer.sh) |
| 46 | [cache_trial](../cryri_runs/cache_trial.yaml) | [параметры](../configs/distillation/cache_trial.json) | [`bash scripts/distillation/run_paired_transfer.sh cache_trial`](../scripts/distillation/run_paired_transfer.sh) |
| 47 | [unseen_final](../cryri_runs/unseen_final.yaml) | [параметры](../configs/distillation/unseen_final.json) | [`bash scripts/distillation/run_unseen_final.sh`](../scripts/distillation/run_unseen_final.sh) |
| 48 | [cache_replay](../cryri_runs/cache_replay.yaml) | [параметры](../configs/distillation/cache_replay.json) | [`bash scripts/distillation/run_paired_transfer.sh cache_replay`](../scripts/distillation/run_paired_transfer.sh) |
| 50 | [package_probe](../cryri_runs/package_probe.yaml) | [параметры](../configs/distillation/package_probe.json) | [`bash scripts/distillation/run_package_probe.sh`](../scripts/distillation/run_package_probe.sh) |
| 51 | [shared_vocab](../cryri_runs/shared_vocab.yaml) | [параметры](../configs/distillation/shared_vocab.json) | [`bash scripts/distillation/run_paired_transfer.sh shared_vocab`](../scripts/distillation/run_paired_transfer.sh) |
| 52 | [package_transfer](../cryri_runs/package_transfer.yaml) | [параметры](../configs/distillation/package_transfer.json) | [`bash scripts/distillation/run_package_transfer.sh`](../scripts/distillation/run_package_transfer.sh) |
| 53 | [w8_attribution](../cryri_runs/w8_attribution.yaml) | [параметры](../configs/distillation/w8_attribution.json) | [`bash scripts/distillation/run_paired_transfer.sh w8_attribution`](../scripts/distillation/run_paired_transfer.sh) |
| 54 | [mix_probe](../cryri_runs/mix_probe.yaml) | [параметры](../configs/distillation/mix_probe.json) | [`bash scripts/distillation/run_mix_probe.sh`](../scripts/distillation/run_mix_probe.sh) |
| 55 | [shared_split](../cryri_runs/shared_split.yaml) | [параметры](../configs/distillation/shared_split.json) | [`bash scripts/distillation/run_paired_transfer.sh shared_split`](../scripts/distillation/run_paired_transfer.sh) |
| 56 | [kv_batched](../cryri_runs/kv_batched.yaml) | [параметры](../configs/distillation/kv_batched.json) | [`bash scripts/distillation/run_kv_probe.sh kv_batched`](../scripts/distillation/run_kv_probe.sh) |

## Исполнение, упаковка, глубина и контрольные панели

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 57 | [cache_batched](../cryri_runs/cache_batched.yaml) | [параметры](../configs/distillation/cache_batched.json) | [`bash scripts/distillation/run_paired_transfer.sh cache_batched`](../scripts/distillation/run_paired_transfer.sh) |
| 58 | [full_w6](../cryri_runs/full_w6.yaml) | [параметры](../configs/distillation/full_w6.json) | [`bash scripts/distillation/run_paired_transfer.sh full_w6`](../scripts/distillation/run_paired_transfer.sh) |
| 59 | [rounding_probe](../cryri_runs/rounding_probe.yaml) | [параметры](../configs/distillation/rounding_probe.json) | [`bash scripts/distillation/run_rounding_probe.sh`](../scripts/distillation/run_rounding_probe.sh) |
| 60 | [joint_six](../cryri_runs/joint_six.yaml) | [параметры](../configs/distillation/joint_six.json) | [`bash scripts/distillation/run_paired_transfer.sh joint_six`](../scripts/distillation/run_paired_transfer.sh) |
| 61 | [delivery_probe](../cryri_runs/delivery_probe.yaml) | [параметры](../configs/distillation/delivery_probe.json) | [`bash scripts/distillation/run_delivery_probe.sh`](../scripts/distillation/run_delivery_probe.sh) |
| 62 | [shared_split_vocab](../cryri_runs/shared_split_vocab.yaml) | [параметры](../configs/distillation/shared_split_vocab.json) | [`bash scripts/distillation/run_paired_transfer.sh shared_split_vocab`](../scripts/distillation/run_paired_transfer.sh) |
| 63 | [matched_final](../cryri_runs/matched_final.yaml) | [параметры](../configs/distillation/matched_final.json) | [`bash scripts/distillation/run_paired_transfer.sh matched_final`](../scripts/distillation/run_paired_transfer.sh) |
| 64 | [ffn_probe](../cryri_runs/ffn_probe.yaml) | [параметры](../configs/distillation/ffn_probe.json) | [`bash scripts/distillation/run_ffn_probe.sh`](../scripts/distillation/run_ffn_probe.sh) |
| 66 | [views_probe](../cryri_runs/views_probe.yaml) | [параметры](../configs/distillation/views_probe.json) | [`bash scripts/distillation/run_views_probe.sh`](../scripts/distillation/run_views_probe.sh) |
| 69 | [batch_delivery](../cryri_runs/batch_delivery.yaml) | [параметры](../configs/distillation/batch_delivery.json) | [`bash scripts/distillation/run_batch_delivery.sh`](../scripts/distillation/run_batch_delivery.sh) |
| 70 | [covariance_probe](../cryri_runs/covariance_probe.yaml) | [параметры](../configs/distillation/covariance_probe.json) | [`bash scripts/distillation/run_covariance_probe.sh`](../scripts/distillation/run_covariance_probe.sh) |
| 70 | [table_probe](../cryri_runs/table_probe.yaml) | [параметры](../configs/distillation/table_probe.json) | [`bash scripts/distillation/run_table_probe.sh`](../scripts/distillation/run_table_probe.sh) |
| 71 | [package_more](../cryri_runs/package_more.yaml) | — | [`bash scripts/distillation/run_package_more.sh`](../scripts/distillation/run_package_more.sh) |
| 72 | [transfer_more](../cryri_runs/transfer_more.yaml) | — | [`bash scripts/distillation/run_transfer_more.sh`](../scripts/distillation/run_transfer_more.sh) |
| 74 | [return_path](../cryri_runs/return_path.yaml) | [параметры](../configs/distillation/return_path.json) | [`bash scripts/distillation/run_return_path.sh`](../scripts/distillation/run_return_path.sh) |
| 75 | [sequence_depth](../cryri_runs/sequence_depth.yaml) | [параметры](../configs/distillation/sequence_depth.json) | [`bash scripts/distillation/run_sequence_depth.sh`](../scripts/distillation/run_sequence_depth.sh) |
| 76 | [token_depth](../cryri_runs/token_depth.yaml) | [параметры](../configs/distillation/token_depth.json) | [`bash scripts/distillation/run_token_depth.sh`](../scripts/distillation/run_token_depth.sh) |
| 77 | [matrix_core](../cryri_runs/matrix_core.yaml) | [параметры](../configs/distillation/matrix_core.json) | [`bash scripts/distillation/run_matrix_core.sh`](../scripts/distillation/run_matrix_core.sh) |
| 78 | [matrix_reason](../cryri_runs/matrix_reason.yaml) | [параметры](../configs/distillation/matrix_reason.json) | [`bash scripts/distillation/run_matrix_reason.sh`](../scripts/distillation/run_matrix_reason.sh) |
| 79 | [matrix_agents](../cryri_runs/matrix_agents.yaml) | [параметры](../configs/distillation/matrix_agents.json) | [`bash scripts/distillation/run_matrix_agents.sh`](../scripts/distillation/run_matrix_agents.sh) |

## Ограничение ранга и общие направления

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 80 | [rank_probe](../cryri_runs/rank_probe.yaml) | [параметры](../configs/distillation/rank_probe.json) | [`bash scripts/distillation/run_rank_probe.sh`](../scripts/distillation/run_rank_probe.sh) |
| 81 | [skip_probe](../cryri_runs/skip_probe.yaml) | [параметры](../configs/distillation/skip_probe.json) | [`bash scripts/distillation/run_skip_probe.sh`](../scripts/distillation/run_skip_probe.sh) |
| 82 | [memory_probe](../cryri_runs/memory_probe.yaml) | [параметры](../configs/distillation/memory_probe.json) | [`bash scripts/distillation/run_memory_probe.sh`](../scripts/distillation/run_memory_probe.sh) |
| 83 | [ffn_study](../cryri_runs/ffn_study.yaml) | [параметры](../configs/distillation/ffn_study.json) | [`bash scripts/distillation/run_ffn_study.sh`](../scripts/distillation/run_ffn_study.sh) |
| 84 | [gate_study](../cryri_runs/gate_study.yaml) | [параметры](../configs/distillation/gate_study.json) | [`bash scripts/distillation/run_gate_study.sh`](../scripts/distillation/run_gate_study.sh) |
| 85 | [basis_study](../cryri_runs/basis_study.yaml) | [параметры](../configs/distillation/basis_study.json) | [`bash scripts/distillation/run_basis_study.sh`](../scripts/distillation/run_basis_study.sh) |
| 86 | [joint_rank](../cryri_runs/joint_rank.yaml) | [параметры](../configs/distillation/joint_rank.json) | [`bash scripts/distillation/run_joint_rank.sh`](../scripts/distillation/run_joint_rank.sh) |
| 87 | [ffn_recovery](../cryri_runs/ffn_recovery.yaml) | [параметры](../configs/distillation/ffn_recovery.json) | [`bash scripts/distillation/run_ffn_recovery.sh`](../scripts/distillation/run_ffn_recovery.sh) |
| 88 | [matched_study](../cryri_runs/matched_study.yaml) | [параметры](../configs/distillation/matched_study.json) | [`bash scripts/distillation/run_matched_study.sh`](../scripts/distillation/run_matched_study.sh) |
| 89 | [joint_basis](../cryri_runs/joint_basis.yaml) | [параметры](../configs/distillation/joint_basis.json) | [`bash scripts/distillation/run_joint_basis.sh`](../scripts/distillation/run_joint_basis.sh) |
| 90 | [fragment_study](../cryri_runs/fragment_study.yaml) | [параметры](../configs/distillation/fragment_study.json) | [`bash scripts/distillation/run_fragment_study.sh`](../scripts/distillation/run_fragment_study.sh) |
| 91 | [rank_bc](../cryri_runs/rank_bc.yaml) | [параметры](../configs/distillation/rank_bc.json) | [`bash scripts/distillation/run_rank_bc.sh`](../scripts/distillation/run_rank_bc.sh) |
| 92 | [rank_match](../cryri_runs/rank_match.yaml) | [параметры](../configs/distillation/rank_match.json) | [`bash scripts/distillation/run_rank_match.sh`](../scripts/distillation/run_rank_match.sh) |
| 93 | [train_depth](../cryri_runs/train_depth.yaml) | [параметры](../configs/distillation/train_depth.json) | [`bash scripts/distillation/run_train_depth.sh`](../scripts/distillation/run_train_depth.sh) |
| 94 | [memory_variants](../cryri_runs/memory_variants.yaml) | [параметры](../configs/distillation/memory_variants.json) | [`bash scripts/distillation/run_memory_variants.sh`](../scripts/distillation/run_memory_variants.sh) |

## Переменная глубина и общая память

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 95 | [elastic_95](../cryri_runs/elastic_95.yaml) | [параметры](../configs/distillation/elastic_95.json) | [`bash scripts/distillation/run_elastic_suite.sh 95`](../scripts/distillation/run_elastic_suite.sh) |
| 96 | [elastic_96](../cryri_runs/elastic_96.yaml) | [параметры](../configs/distillation/elastic_96.json) | [`bash scripts/distillation/run_elastic_suite.sh 96`](../scripts/distillation/run_elastic_suite.sh) |
| 97 | [elastic_97](../cryri_runs/elastic_97.yaml) | [параметры](../configs/distillation/elastic_97.json) | [`bash scripts/distillation/run_elastic_suite.sh 97`](../scripts/distillation/run_elastic_suite.sh) |
| 98 | [elastic_98](../cryri_runs/elastic_98.yaml) | [параметры](../configs/distillation/elastic_98.json) | [`bash scripts/distillation/run_elastic_suite.sh 98`](../scripts/distillation/run_elastic_suite.sh) |
| 99 | [elastic_99](../cryri_runs/elastic_99.yaml) | [параметры](../configs/distillation/elastic_99.json) | [`bash scripts/distillation/run_elastic_suite.sh 99`](../scripts/distillation/run_elastic_suite.sh) |
| 100 | [elastic_100](../cryri_runs/elastic_100.yaml) | [параметры](../configs/distillation/elastic_100.json) | [`bash scripts/distillation/run_elastic_suite.sh 100`](../scripts/distillation/run_elastic_suite.sh) |
| 101 | [elastic_101](../cryri_runs/elastic_101.yaml) | [параметры](../configs/distillation/elastic_101.json) | [`bash scripts/distillation/run_elastic_suite.sh 101`](../scripts/distillation/run_elastic_suite.sh) |
| 102 | [elastic_102](../cryri_runs/elastic_102.yaml) | [параметры](../configs/distillation/elastic_102.json) | [`bash scripts/distillation/run_elastic_suite.sh 102`](../scripts/distillation/run_elastic_suite.sh) |
| 103 | [elastic_103](../cryri_runs/elastic_103.yaml) | [параметры](../configs/distillation/elastic_103.json) | [`bash scripts/distillation/run_elastic_suite.sh 103`](../scripts/distillation/run_elastic_suite.sh) |
| 104 | [elastic_104](../cryri_runs/elastic_104.yaml) | [параметры](../configs/distillation/elastic_104.json) | [`bash scripts/distillation/run_elastic_suite.sh 104`](../scripts/distillation/run_elastic_suite.sh) |
| 105 | [elastic_105](../cryri_runs/elastic_105.yaml) | [параметры](../configs/distillation/elastic_105.json) | [`bash scripts/distillation/run_elastic_suite.sh 105`](../scripts/distillation/run_elastic_suite.sh) |

## Увеличенные ранги FFN в варианте B

| № | Профиль Cryri | Одноимённый JSON | Команда worker |
|---:|---|---|---|
| 106 | [candidate_b](../cryri_runs/candidate_b.yaml) | [параметры](../configs/distillation/candidate_b.json) | [`bash scripts/distillation/run_candidate_b.sh --execute`](../scripts/distillation/run_candidate_b.sh) |
| 107 | [candidate_b_plus](../cryri_runs/candidate_b_plus.yaml) | [параметры](../configs/distillation/candidate_b_plus.json) | [`bash scripts/distillation/run_candidate_b.sh --b-plus --execute`](../scripts/distillation/run_candidate_b.sh) |

### Сравнение B+ и B-rank

[B-rank](candidate-b-rank.md) использует [конфигурацию переноса ранга](../configs/distillation/candidate_b_rank.json)
поверх B+. У него нет отдельного YAML. Сам профиль B+ выполняет только первый этап.
В последовательной паре второй этап начинает обучение заново и использует измерения
первого для выбора рангов. Для этой пары проверяются два отдельных набора артефактов.

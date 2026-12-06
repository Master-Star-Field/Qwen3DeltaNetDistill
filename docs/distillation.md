# OCC-4B distillation

This implementation trains eight independent replacements for OCC-4B. Each variant replaces
one group of three Gated-DeltaNet decoder blocks. The other 29 decoder blocks retain the
teacher weights. The existing `occ` package remains the separate memory-layer research code.

## Layout

| Directory | Contents |
| --- | --- |
| `src/occ_distill/data/` | Pinned downloads, conversation splits, formatting and token quotas |
| `src/occ_distill/models/` | Teacher loading, narrower blocks and explicit recurrent state |
| `src/occ_distill/training/` | Initialization, reconstruction, prediction matching and checkpoints |
| `src/occ_distill/evaluation/` | Benchmark preparation, inference engine, scores and latency |
| `src/occ_distill/web/` | Standard-library HTTP server and static tracker assets |
| `src/occ_distill/artifacts/` | Verified checkpoint and evaluation backups through rclone |
| `src/occ_distill/runtime/` | Paths, atomic files, provenance and Comet integration |
| `configs/distillation/` | Fixed experiment protocol, source revisions and evaluation IDs |
| `requirements/` | GPU training and evaluation dependency pins |
| `scripts/distillation/` | Linux GPU environment installation |
| `tests/distillation/` | CPU checks and opt-in GPU numerical checks |

`AGENTS.md` contains the executable stage order and recovery commands. All generated files go
under `OCC_DISTILL_WORKDIR`. The default is `artifacts/occ-distill` under the current directory.
Use an absolute value when commands run from different directories or job workers.

## Environment

The full experiment targets one Linux NVIDIA H200 with approximately 140 GiB of VRAM,
Python 3.12, a driver compatible with CUDA 12.8 and approximately 400 GB of disk.
CPU development and the tracker use the repository's ordinary Python environment.
Training and CUDA inference use `.venv-distill`, installed separately from the memory experiments.

The numerical dependencies and upstream evaluator commits are pinned. The installation records
its complete resolved environment in `runs/environment.freeze.txt`. The root `uv.lock` covers
the existing scaffold and CPU development environment. The two GPU requirement files list the direct dependencies.
`requirements/distillation-linux.lock` pins the resolved Python dependencies for Linux x86_64
and Python 3.12. CUDA PyTorch is installed first from its dedicated wheel index.

Each real experiment command requires `--comet`. Configure `COMET_MODE=online`,
`COMET_WORKSPACE`, `COMET_PROJECT_NAME` and `COMET_API_KEY` through the worker's environment.
The run writes metrics and checkpoint manifests locally as well as logging to Comet.
Credentials belong in the machine's private configuration.

## Fixed model and training protocol

| Property | Teacher group | Replacement group |
| --- | ---: | ---: |
| Sequential decoder blocks | 3 | 3 |
| Residual width | 2,560 | 2,560 |
| Key heads / value heads | 16 / 32 | 16 / 32 |
| Key dimension / value dimension per head | 128 / 128 | 64 / 64 |
| FFN intermediate width | 9,216 | 4,096 |
| Parameters | 338,771,520 | 157,842,816 |
| FP32 recurrent state per request | 6 MiB | 1.5 MiB |

OCC's text backbone contains 4,205,751,296 parameters. Each one-group variant contains
4,024,822,592. All eight replacements are stored together, while evaluation installs one at
a time. The eight full-attention layers retain their original KV-cache dimensions.

`training.json` documents this fixed experiment. Changing architecture, budgets or batching
requires corresponding implementation changes and a separate artifact directory. These JSON
files record the scientific protocol rather than providing a generic architecture search API.

| Dataset | Split | Share | Main training tokens |
| --- | --- | ---: | ---: |
| `nvidia/Nemotron-SFT-Agentic-v4` | `tool_calling` | 40% | 3,200,000 |
| `nvidia/Nemotron-SFT-Agentic-v4` | `knowledge_agent` | 30% | 2,400,000 |
| `nvidia/Nemotron-SFT-Agentic-v2` | `search` | 20% | 1,600,000 |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4` | `chat` | 10% | 800,000 |
| **Total** | | **100%** | **8,000,000** |

Validation and held-out reconstruction data each contain 128,000 tokens in the same proportions.
Calibration uses 32,000 training tokens. Prediction matching reuses 1,000,000 training tokens.
Splits use conversation families before token selection, with lexical benchmark-overlap filtering.
BrowseComp-Plus queries are decoded from their public encrypted representation before that check.
The first 50,000 records of each pinned source form the candidate pool. The manifest records
exact counts, source offsets, family IDs and hashes.

### Initialization

For each original block, collect Q/K Gram matrices and the squared contribution statistics
of value channels and FFN neurons. Strong rank-revealing QR selects 64 shared Q/K coordinates
per key head. Contribution scores select 64 shared value coordinates across value heads and
4,096 FFN neurons. Slice every connected projection, convolution and normalization parameter
consistently. Scalar decay and update gates retain their teacher values.

Fit the GDN output projection, then the FFN down projection. For retained weights `W0`, actual
student features `U` and teacher target `Y`, the correction solves

```text
(UᵀU + λI) ΔW = Uᵀ(Y − U W0)
λ = max(0.001 × mean(diag(UᵀU)), 1e-8)
W = W0 + ΔW
```

Replay the full calibration conversation when computing recurrent features. Initialize the
first narrow block using the teacher group input. Feed its actual output into the second
narrow block's fit, then do the same for the third. Teacher targets stay fixed throughout.
This compensates for errors introduced by the preceding narrow blocks.

### Hidden reconstruction

One frozen teacher pass supplies all eight group inputs and targets. Each independent student
consumes its corresponding teacher input. Teacher outputs continue through the teacher path.
For group `g`, the minibatch objective is

```text
L_g = Σ(real tokens) ||student_g(x) − teacher_g(x)||²
      / max(Σ(real tokens) ||teacher_g(x) − x||², denominator floor)
```

Every real token contributes. Activations are consumed online. The persistent activation data
is limited to the small initialization cache and bounded diagnostic states.

Numerical recurrent, convolution and attention states continue across contiguous 2,048-token
chunks. Gradients stop at chunk boundaries. States reset at each conversation beginning.
Weights update only after the complete conversation minibatch. Batches target 32,768 real
tokens with at most 16 conversations. Student weights, gradients and optimizer moments use
FP32, matrix operations use BF16 autocasting and recurrent state uses FP32.

AdamW uses betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay `0.01` and gradient clipping at 1.
The reconstruction learning rate peaks at `2e-4`, warms up over 5% of tokens and follows cosine
decay to 10% of its peak. Fixed validation runs after initialization, near 4M tokens and at 8M.

### Prediction matching

Insert each replacement into OCC, share the unchanged teacher prefix, and run separate teacher
and hybrid suffix states. Only replacement weights train. Frozen suffix layers pass gradients
to the replacement. Minimize forward KL from teacher probabilities to hybrid probabilities at
positions predicting assistant tokens. Vocabulary calculations use tiles of 64 positions.

Each group receives 1M reused training tokens, with at most four conversations per batch.
Continue its AdamW moments with a phase-specific learning-rate peak of `5e-5` and the same
warmup/decay rule. Validate forward KL after each group. This is distillation fine-tuning inside
the full model.

## Evaluation

The default schedule finishes each suite for OCC and groups 0–7 before advancing to the next.

| Suite | Scored items per model | Scoring and prompt rules |
| --- | ---: | --- |
| Six tinyBenchmarks | 600 | Published completion prompts, raw per-item scores and official IRT++ |
| RULER | 120 | Four tasks × three lengths × ten examples, official string-match rule |
| BFCL v4 | 200 | Fixed episodes, official environments and checkers, native OCC tool calls |
| BFCL Memory | 40 | Five complete histories, 37 prerequisite conversations, eight queries each |
| BrowseComp-Plus | 40 | Full-corpus BM25 environment, normalized exact match |
| **Total** | **1,000** | **9,000 items across nine models** |

The tiny tasks are tinyArc, tinyHellaswag, tinyMMLU, tinyTruthfulQA, tinyWinogrande and tinyGSM8k.
All use `apply_chat_template=False`. RULER puts the official instruction into OCC's user turn
and the official answer prefix into its assistant turn, with thinking disabled. Actual input
lengths include chat framing. BFCL and search use OCC's native XML tool format.

BrowseComp-Plus uses BM25 `k1=0.9`, `b=0.4`, five results per search, a 2,048-token observation
cap, 30 tool calls and 8,192 assistant tokens per question. Its exact-match score is a custom
retrieval protocol result. Human alias adjudication remains a separate manual stage.
Quality differences use 10,000 paired bootstrap resamples. BFCL Memory resamples five scenarios.

Vendor code and datasets use immutable revisions. RULER's external essay URLs are fetched from
its pinned URL list and the resulting corpus hash is saved. To reproduce an existing run,
restore its prepared benchmark files or supply its saved `PaulGrahamEssays.json` to
`fetch-vendors --ruler-essays`. Fresh downloads can reflect changes to those external essays.

Latency starts after every score is complete and compares OCC with group 0 only. It measures
batches 1, 8 and 32 at prompt lengths 512, 4,096, 16,384 and 32,768, with 256 generated tokens
and five repetitions. Additional 2,048-token continuations check long decoding. The runner
records p50/p95 TTFT, inter-token latency, throughput, memory and cache bytes. Tokenization is
excluded from TTFT. Warmup includes prefill, CUDA graph capture and eight decode steps.

## Checkpoints and recovery

Checkpoint directories contain all eight replacement state dictionaries, optimizer moments,
progress, CPU/CUDA RNG state, retained indices and provenance. `READY` marks an atomically
published directory. `BACKUP` marks milestones. `latest.json` uses a relative checkpoint name.
The loader also resolves historical absolute pointers against the current work directory.

Reconstruction resumes at a completed conversation-batch checkpoint. Prediction matching saves
a milestone after each group and resumes from the next group. An interrupted group restarts
from its preceding milestone. Milestones remain local, while only one rolling reconstruction
checkpoint is retained.

A relocated run needs its tokenized data, checkpoint folder and retained-index file. Re-run
`fetch` on the new machine to write the local teacher snapshot path. `--resume` accepts an
explicit checkpoint directory. Restore validation JSON and event logs to preserve tracker history.
The package reads the existing `training.pt` format directly.

Evaluation resumes completed suites and episodes. Its provenance file binds results to the
configuration, prepared inputs, checkpoint and implementation. Use a separate artifact directory
for a changed comparison. Memory resume additionally needs the saved `memory-state` directory.

## Tracker and backups

The tracker binds to loopback port 18080. It displays training and validation curves, GPU
telemetry, 90 benchmark/model progress cells, separate score tables with colored changes,
latency comparisons and backup receipts. It can read a restored work directory on a CPU machine.
GPU telemetry becomes available when `nvidia-smi` is present.

Set `OCC_DISTILL_BACKUP_REMOTE` to an rclone destination containing a unique run directory.
`OCC_DISTILL_RCLONE_CONFIG` optionally selects an existing private rclone configuration file.
The backup stage copies marked milestones and a compressed evaluation snapshot. It verifies
each copy with `rclone check` before publishing a receipt. The evaluation snapshot includes
code, configuration, tokenized data, prepared small benchmark inputs and the RULER essay corpus.
Large model downloads, raw source pools and the BM25 index can be recreated from their pins.

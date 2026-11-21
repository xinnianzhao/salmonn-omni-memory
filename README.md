# SALMONN-Omni Memory

Test-time-training (TTT) long-term memory for [SALMONN-Omni](https://github.com/Yu-Doit/salmonn-omni-dev)
streaming speech conversations.

Frozen speech embeddings and assistant text form one causal timeline. A bounded
active window (RAW 1024 + HANDOFF 3072 positions) evicts older positions into a
learned TTT memory of 2048 tokens: per-head fast-weight MLPs are updated online
with reconstruction objectives while the conversation streams, and the
committed memory is read back as a prefix for the frozen LLM. Training uses one
final QA per conversation with an answer-only outer loss; evaluation compares
η (online updates enabled) against η=0 (same schedule, no fast-weight change).

The upstream SALMONN-Omni source is vendored under
[`salmonn-omni-dev/`](salmonn-omni-dev/), so this repository runs standalone.
The vendored `datasets.py` natively supports two data formats (see
[`data/README.md`](data/README.md)):

- **`conv_ttt`** — GigaSpeech long real conversations with OSD overlap
  annotations (backchannel / barge-in) and assistant-echo training; the
  upstream total-duration caps are lifted (each encoder call still receives at
  most 30 s of audio).
- **`conv_v2`** — synthetic multi-session conversations (e.g.
  ConversationChronicles + batch TTS) in the upstream layout, produced by
  [salmonn-omni-memory-data](https://github.com/xinnianzhao/salmonn-omni-memory-data).

## Experiments

| Configuration | Commit policy | Inner auxiliary objective | Fast weights |
|---|---|---|---|
| [Full](configs/full.yaml) | Full HANDOFF | Long-span, weight 1, lag 1024 | BF16 |
| [Fixed](configs/fixed.yaml) | 512 write slots | Long-span, weight 1, lag 1024 | BF16 |
| [Replay](configs/replay.yaml) | Full HANDOFF | Historical denoising, weight 0.25 | FP32 |

Retained ablations (all extend Fixed):

| Ablation | Config | Switch |
|---|---|---|
| Dual-path TTT (separate audio/text writers + pools) vs the default shared pool | [ablations/dual_ttt.yaml](configs/ablations/dual_ttt.yaml) | `setup.ttt_architecture: dual`, `memory.text_memory_tokens` / `memory.audio_memory_tokens` |
| No final RMS residual matching | [ablations/no_rms.yaml](configs/ablations/no_rms.yaml) | `memory.rms_residual_enabled: false` |
| Upstream-balanced inner writer | [ablations/upstream_balanced.yaml](configs/ablations/upstream_balanced.yaml) | `memory.inner_update_rule: upstream_balanced` |

Benchmarks: GigaSpeech long (3902 train / 497 leave-out episodes) and
LongMemEval (pilot100, user-TTS audio). Judged by Qwen3-32B with a 1–5 rubric
(see [`llm_judge/`](llm_judge/)). Retained metrics live in
[`results/`](results/); the current results do not demonstrate a reliable
benefit from test-time updates.

## Setup

Python 3.12 with separate SALMONN and judge environments
([docs/reproduction.md](docs/reproduction.md) records exact versions):

```bash
# SALMONN training / rollout environment
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==4.49.0 peft accelerate deepspeed lhotse kaldifeat \
            safetensors tokenizers numpy PyYAML soundfile
pip install flash-attn --no-build-isolation
pip install -e '.[train]'
```

Required assets (paths go into an untracked `configs/local.yaml`, template in
[configs/paths.example.yaml](configs/paths.example.yaml)): SALMONN-Omni
checkpoint + architecture JSON, Llama-3-8B-Instruct, CosyVoice2-0.5B, WeText.
Checkpoints are written under `SALMONN_CHECKPOINT_ROOT` (default
`checkpoints/runs/`).

## Train

```bash
# 1. materialize frozen-embedding timelines for the training data
SPLIT=train PARTS=2 bash scripts/run_extract.sh      # scripts/extract_timeline.py

# 2. single-step smoke test (1 GPU)
VARIANT=smoke NPROC=1 bash scripts/run_train.sh

# 3. five-epoch main runs (8 GPUs, DeepSpeed ZeRO-2)
VARIANT=full  NPROC=8 bash scripts/run_train.sh
VARIANT=fixed NPROC=8 bash scripts/run_train.sh
VARIANT=replay NPROC=8 bash scripts/run_train.sh

# ablations
CONFIG=configs/ablations/dual_ttt.yaml NPROC=8 bash scripts/run_train.sh
CONFIG=configs/ablations/no_rms.yaml   NPROC=8 bash scripts/run_train.sh

# Slurm template
sbatch scripts/slurm/train.slurm
```

## Evaluate

```bash
# rollout: η and η=0 conditions (GPU)
VARIANT=fixed DATASET=gigaspeech CONDITION=eta  bash scripts/run_rollout.sh
VARIANT=fixed DATASET=gigaspeech CONDITION=eta0 bash scripts/run_rollout.sh

# judge + scores: serves Qwen3-32B with vLLM, then judges and aggregates
VARIANT=fixed DATASET=gigaspeech bash llm_judge/run_judge.sh

# Slurm: rollout array then dependent judge
sbatch scripts/slurm/rollout.slurm
sbatch --dependency=afterok:<rollout-job-id> llm_judge/slurm/judge.slurm
```

Both wrap [scripts/evaluate.py](scripts/evaluate.py), the single checked
entry point for three models × two benchmarks; outputs land under
`artifacts/eval/<dataset>/<variant>/`.

## Repository layout

```
salmonn-omni-dev/   vendored upstream SALMONN-Omni (datasets.py extended with conv_ttt)
salmonn_omni_ttt/   TTT memory package: memory/ (shared + dual writers), runtime/,
                    integration/ (adapter, LoRA, prefix packing), data/, training/
configs/            base + full/fixed/replay/smoke, eval views, ablations
scripts/            train / extract / rollout entry points (+ Slurm templates)
llm_judge/          vLLM Qwen3-32B serving, judge prompts, scoring scripts
data/               data-format contract + small samples (real data stays local)
docs/               architecture, reproduction, third-party notices
results/            retained metrics of the three main runs
```

## Acknowledgements

Built on SALMONN-Omni, Llama 3, CosyVoice, WeText, GigaSpeech, LongMemEval and
Qwen3; see [docs/third_party.md](docs/third_party.md).

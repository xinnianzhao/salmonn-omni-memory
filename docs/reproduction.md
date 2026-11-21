# Reproduction guide

## Environment and model assets

The tested training environment used Python 3.12.13, CUDA 12.8,
PyTorch/torchaudio 2.7.1+cu128, Transformers 4.49.0, and FlashAttention 2.8.3.
[README dependency list](../README.md#dependencies) records the overlay's
important package versions; it is **not** a complete upstream dependency lock.
Install SALMONN-Omni and CosyVoice/Matcha-TTS requirements in that environment,
keeping these versions compatible. Do not put SALMONN's source root on
`PYTHONPATH` (its `datasets.py` can shadow Hugging Face datasets).

Use the installation commands in the README; package lists are maintained there
instead of in a separate requirements directory.

H100 needs SM90 kernels; B200 needs SM100 kernels. Do not reuse an SM100-only
wheel on H100. `check_salmonn_h100_env.py --help` runs actual dense/varlen kernel
checks for a selected H100 overlay. CPU import success alone is not a GPU test.
The existing local machine overlays were retained but excluded from publication;
readers should use normal complete environments, not reconstruct scratch repairs.

Populate `configs/local.yaml` from [paths.example.yaml](../configs/paths.example.yaml).
All keys belong under `upstream`; this file is prohibited from overriding losses
or memory budgets. It supplies an unmodified SALMONN source checkout, the exact
base SALMONN checkpoint plus architecture JSON, Meta-Llama-3-8B-Instruct,
CosyVoice2-0.5B, and a local `pengzhendong/wetext` snapshot. A path placeholder is
not a substitute for obtaining the actual model under its license. The original
architecture JSON is important even when its location differs from the checkpoint.

```bash
export SALMONN_PATHS_FILE=configs/local.yaml
python scripts/validate_config.py configs/full.yaml
```

SALMONN/CosyVoice code dependencies must be importable; for CosyVoice this usually
includes its repository root and `third_party/Matcha-TTS`. The overlay does not
modify upstream files. Local WeText assets avoid unintended network downloads.
Frozen/zero-weight TTS training does not imply that all upstream constructor
dependencies can be omitted.

Judge uses a **separate** Python 3.12 environment. Recorded working versions are
vLLM 0.22.1, PyTorch 2.11.0+cu128, Transformers 5.14.1; see
[README dependency list](../README.md#dependencies). Install its CUDA-compatible
binaries independently and provide `QWEN_MODEL` as a local Qwen3-32B snapshot
or use the default model ID. Do not upgrade the SALMONN environment to these
Transformers versions. Model acquisition may require network access, but scoring
can be entirely local after download. The server binds to loopback.

`SALMONN_ENV_SCRIPT` and `QWEN_ENV_SCRIPT` optionally source site-specific
activation files. Alternatively activate the desired environment before launch.
`GPU_MODULE` and `CUDA_MODULE` optionally load cluster modules; no site/account
is hard-coded in the public launchers.

## Eight-GPU training and paired evaluation

Prepare/extract/merge both splits using [data.md](data.md). All three policies
reuse the full timelines. New output directories differ from retained dated
experiments, so a new run cannot silently overwrite their final checkpoints.
Training and default evaluation checkpoint lookup share `SALMONN_CHECKPOINT_ROOT`,
defaulting to `checkpoints/runs`.

### Resumable training checkpoints (2026-10-28)

TTT training now defaults to `training.save_only_model: false`. The existing
save frequency is unchanged. Each `checkpoint-N/` contains the compact
`memory_state.pt`, optimizer and scheduler state, per-rank RNG state and
`trainer_state.json`. ZeRO-2 uses DeepSpeed's native optimizer shards and saves
with `exclude_frozen_parameters=True`; the frozen 8B base is loaded from its
original source rather than duplicated into every checkpoint. External HF
schedulers are saved separately when needed; AMP scaler saving remains HF's
responsibility.

`resume_state.json` is published only after all expected files/ranks exist.
Resume with the checkpoint DIRECTORY, not its `memory_state.pt`:

```yaml
training:
  resume_from_checkpoint: /persistent/run/checkpoint-1412
```

The resumed run must retain the same base/data, allocator implementation, world
size, batch size and original schedule. Trainer restores Adam moments/master
weights, scheduler, step/epoch counters and RNG, then skips already consumed
batches. Different settings require an intentional weights-only warm start
using `initial_memory_checkpoint`, not an exact-resume claim.

Old checkpoints saved with `save_only_model: true` have no optimizer/RNG state;
that state cannot be reconstructed. They remain usable for inference and warm
starts. The root-level final `memory_state.pt` is also an inference export;
the numbered checkpoint directories hold resumable training state. Existing
checkpoint retention is unchanged; no older model checkpoints are removed by
this repair.

Validation uses a tiny frozen-base model: compare uninterrupted four steps with
two steps, save, restart and two more steps, including optimizer and RNG equality.
CPU tests: `tests/test_training_resume.py`. Real single-B200 ZeRO-2 verification:
a one-off resume-verification job, three fresh
processes, no speech data or formal model training.
The single-B200 ZeRO-2 verification **passed**: final parameters were bitwise
equal, with equal FP32 master weights, Adam moments, scheduler and RNG state;
frozen parameters were absent from the DS module checkpoint. CPU regression:
57 tests passed. See [GPU verification output](../artifacts/checkpoint_resume/11747448/summary.json).
This verifies one-GPU checkpoint continuation, not eight-GPU NCCL stability.

The pruned local B200 environment needed two original runtime files restored:
CPython 3.12.13's `latin_1` codec (NumPy RNG unpickling) and DeepSpeed 0.19.0's
`utils/zero_to_fp32.py` (copied during native checkpoint saving). The latter is
restored on a login node with:

```bash
env -u PYTHONHOME -u PYTHONPATH /usr/bin/python3 -B \
  # restore the DeepSpeed package source (zero_to_fp32.py) in your environment
```

The SHA-verified official source compiles identically to the retained installed
bytecode; package versions are unchanged. This is a runtime repair, not a
substitute optimizer or checkpoint implementation. Training now checks these
assets before loading the base and starting a long run.
Configs name `full`, `fixed`, `replay`, and `smoke` subdirectories; these are not
created under the repository. Override the root for another machine. The retained
dated experiment directories sit directly under the same root; pass their full
`memory_state.pt` path via `CHECKPOINT` when evaluating existing results.
Batch 2 × accumulation 2 × 8 GPUs gives effective batch 32. Each run trains
5 epochs and performs teacher-forced recall controls once per epoch. These
controls are separate from the later autoregressive rollout and Qwen judge.

```bash
mkdir -p logs
# Pass your site's --clusters/--partition/--account options to each sbatch.
# Smoke: override the eight-GPU template to one GPU and one training step.
VARIANT=smoke NPROC=1 sbatch --gpus-per-node=1 --cpus-per-task=8 scripts/slurm/train.slurm
# Submit formal runs after checking the smoke loss and merged inputs.
VARIANT=full sbatch scripts/slurm/train.slurm
VARIANT=fixed sbatch scripts/slurm/train.slurm
VARIANT=replay sbatch scripts/slurm/train.slurm
```

For extraction use `SPLIT=train sbatch scripts/slurm/extract.slurm` (two shards)
or `SPLIT=eval PARTS=1 sbatch --array=0 scripts/slurm/extract.slurm`.
Merge after all shards succeed; extraction completion alone does not create the
final merged manifest. Dependent training must depend on the **merge**, not just
the extraction array. Templates do not schedule/monitor downstream jobs by themselves.

```bash
# One array task per condition; each covers the full benchmark, not a shard.
export VARIANT=fixed DATASET=longmemeval
rollout_job=$(sbatch --parsable scripts/slurm/rollout.slurm)
rollout_job=${rollout_job%%;*}  # sbatch may append a cluster name
sbatch --dependency="afterok:${rollout_job}" scripts/slurm/judge.slurm
```

For retained checkpoints set `CHECKPOINT` for both jobs; locate the matching
directory in [provenance.json](../results/provenance.json). `OUTPUT_ROOT` is an
optional shared rollout/judge override. Default answers are greedy, up to 128
tokens. The η=0 control still performs static transformations, compression, and
prefix reading: it is not an unmodified source baseline.

The judge starts Qwen with one GPU, 8192 context positions, eager execution,
FLASH_ATTN, and the preserved [rubric](../prompts/contextdialog/judge_system.txt).
It validates both prediction sets before scoring. If you already run a server,
skip the server wrapper:

```bash
python scripts/evaluate.py judge --variant fixed --dataset longmemeval \
  --base-url http://127.0.0.1:8001/v1
```

Do not request more concurrent GPU jobs than the site permits. `sbatch` failure
is not a successful submission; inspect its exit status/job ID. All new log
filenames begin with `%j` or `%A_%a`.

## Results and verification

`evaluate.py` validates checkpoint/config identity, expected sample counts,
unique IDs, successful generation, and effective η. It then runs the original
judge/scoring code. `summarize_handoff_results.py` audits raw predictions and
reconstructs LongMemEval's assistant-placeholder duration with the tokenizer:

```bash
python scripts/summarize_handoff_results.py --output-json artifacts/handoff_summary.json
# Original workspace's dated result layout:
python scripts/summarize_handoff_results.py --layout retained \
  --output-json artifacts/retained_summary.json
```

This table audit covers the five comparisons already in `0_results.md`;
LongMemEval Replay's separate metrics are preserved in `results/longmemeval/replay`.
`export_results.py` is a maintainer export of original local artifacts, not a
substitute for fresh inference or a data downloader. Numeric per-ID records in
`results/handoff_summary.json` permit inspection without downloading conversations.

Cleanup validation was CPU-only: unit tests, command construction, shell syntax,
retained checkpoint/config matching, and source-only bundle tests. It did not
rerun multi-GPU training, complete generation, or Qwen on the cleaned launchers.
Exact trained checkpoints/data, upstream snapshot provenance, and release
permissions remain prerequisites; see [third_party.md](third_party.md).

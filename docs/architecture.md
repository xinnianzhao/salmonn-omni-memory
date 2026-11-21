# Causal memory dataflow

The public training interface is `conv_ttt` plus a full chronological timeline.
`conv_v2` in the upstream checkout is unchanged. `conv_ttt` removes dataset-level
40-second/125-second truncation; it does not make hardware memory unlimited.
Long waveform encoding is chunked, while timeline replay is bounded by runtime
position budgets. The cached embeddings are from frozen speech/text connectors.

```text
history + final user query                 gold assistant answer
           |                                        |
frozen SALMONN + conv_ttt semantics          causal teacher forcing
           |                                        |
full timeline sidecar (NOT pre-split)                 |
           |                                        |
RAW (1024 positions) -> HANDOFF (3072 positions)      |
                            |                       |
               filter WRITE-eligible positions      |
                  audio / text / boundaries          |
                            |                       |
                   256-slot TTT minibatches           |
                            |                       |
               commit according to selected policy   |
                            |                       |
                  memory pool (up to 2048)            |
                            |                       |
    [memory delimiters + memory | HANDOFF | RAW] + answer suffix
                            |
         one cache-free LLM forward, answer-only outer loss
```

## Two independent clocks

RAW/HANDOFF count **all semantic positions**, including state/silence. The TTT
write buffer counts only eligible tokens. Echo audio stays in the active
timeline but is excluded from TTT writes. HANDOFF remains LLM-visible until
its corresponding candidates commit; losing state/silence in the write filter
does not prematurely discard that visible span.

| Policy | Fast-weight updates | Memory-prefix refresh |
|---|---|---|
| `fixed_write` | Every 256 write slots | Every 512 slots; if HANDOFF fills first, pad the residual minibatch and finish the 512-slot group |
| `handoff_full` | When HANDOFF fills, scan its write tokens in 256-slot blocks | One commit for the whole HANDOFF; pad only the final incomplete minibatch |

Padding never becomes a valid memory candidate. An entirely padded update is
a no-op, but still counts as a scheduled call. Uncommitted staged candidates
are not part of the final committed-memory write count. End-of-input does not
force an extra artificial commit. All policies share the same timeline files.

## Training, evaluation, and future online use

Training causally replays **history + query**, then constructs the final
prefix once. Gold answer tokens are never preloaded into the sidecar or fast
weights. Only final-answer lexical tokens and EOT receive outer labels. Inner
reconstruction/long-span/replay losses drive fast-weight updates; they are not
simply added to the answer loss as another independent outer objective.

`CausalEvaluationRuntime` uses the same allocator. On a memory-version change,
the old LLM cache is invalidated and the complete visible prefix is prefetched
again. Without a commit it reuses KV and appends only newly visible positions.
TTT update -> compression commit -> new-prefix prefill have data dependencies;
the current implementation does not claim asynchronous overlap of these stages.

```python
start = cuda_event()
prefill(new_memory_prefix + handoff + raw, chunk_size=256)
end = cuda_event()
synchronize(end)
prefill_delay_ms = elapsed(start, end)
```

This measures GPU prefill work, not encoder/TTT time, total answer latency, or
real-time-factor. A future live demo uses the online timeline builder and the
same session; the checked benchmarks replay cached/offline audio timelines.
The upstream public speech API does not expose a reusable encoder KV cache:
the live builder re-encodes cumulative utterance prefixes and publishes only
stable new embeddings. This is not a claim of token-by-token encoder efficiency.

## Implementation boundaries

- [session.py](../salmonn_omni_ttt/runtime/session.py): chronological allocation,
  eviction, filtered writes, padding, and commit visibility.
- [manager.py](../salmonn_omni_ttt/memory/manager.py),
  [ttt.py](../salmonn_omni_ttt/memory/ttt.py),
  [replay.py](../salmonn_omni_ttt/memory/replay.py): fast-weight math, explicit
  compression, historical denoising; these numerical implementations were
  preserved during repository cleanup.
- [model.py](../salmonn_omni_ttt/integration/model.py): training prefix and
  answer-only forward. Retired pre-split/oracle/dual-manager public paths were removed.
- [evaluation.py](../salmonn_omni_ttt/runtime/evaluation.py): KV invalidation/reuse.
- [collator.py](../salmonn_omni_ttt/data/collator.py): prevents duplicate queries
  and gold-answer leakage.

Some serialized config fields remain for reading retained checkpoint manifests;
they do not restore removed setup IDs or old command-line interfaces. Supported
setup IDs are 4 (shared TTT) and 1 (source control); the three published training
configurations all use 4.

## Opt-in upstream-balanced writer (combined ablation)

`memory.inner_update_rule` defaults to `legacy_mean`: the retained runs and jobs
already running keep their original feature/head-mean MSE and block-mean gate.
`upstream_balanced` selects a separate implementation in
[upstream_update.py](../salmonn_omni_ttt/memory/upstream_update.py), with identical
parameter names/shapes and no change to timeline formats or commit clocks.

The new writer follows Video-SALMONN S's token-wise gate and half-squared-L2
feature **sum**, using one independent update per head:

```text
g[h,i] = sigmoid(eta_weight[h] @ embedding[i] + eta_bias[h])
q[i]   = (n_valid / N_physical) * p[modality(i)] / n[modality(i)]
L      = sum_h sum_i q[i] * g[h,i] * 0.5 * ||prediction[h,i] - target[h,i]||²
W[h]   = W[h] - (eta_base / head_dim) * dL/dW[h]
```

`p` normalizes positive audio/text priors over modalities present in each block;
defaults are 1:1. Padding and excluded control tokens have zero weight. With one
modality (or balancing disabled), `q=1/N_physical` for valid targets, matching the
upstream reduction. This normalized modality balancing is our multimodal
extension, not a claim that upstream Video-SALMONN S uses it. The existing
long-span objective is independently weighted by the same rule, then added with
the unchanged long-span coefficient. The detached explicit derivative and
differentiable training path implement the same update.

Reference implementation:
[ttt_layer.py](https://github.com/bytedance/SALMONN/blob/video-salmonn-S/qwenvl/model/ttt/ttt_layer.py),
[ttt_mlp_cg.py](https://github.com/bytedance/SALMONN/blob/video-salmonn-S/qwenvl/model/ttt/ops/ttt_mlp_cg.py),
[cg_utils.py](https://github.com/bytedance/SALMONN/blob/video-salmonn-S/qwenvl/model/ttt/ops/cg_utils.py).
This is a writer-rule comparison, not a reproduction of the complete video model.

The combined experiment uses
[fixed_upstream_balanced.yaml](../configs/ablations/fixed_upstream_balanced.yaml):
old train3902/eval497, five epochs, echo=1, answer-only outer loss, fixed-write
256/512 cadence, 2048 memory tokens, RAW1024/HANDOFF3072, RMS/alpha=0.5 and
long-span=1024/weight=1 are retained. New settings are the writer rule,
eta_base=0.1 and FP32 fast-state accumulation (to avoid rounding away updates).
It trains from scratch, not by reinterpreting an already-trained legacy writer.

`train_ttt/reconstruction_mse` is the ungated, normalized diagnostic. In the new
mode, `train_ttt/inner_loss` and `reconstruction_loss` report the differentiated
gated half-L2 objective and are **not** numerically comparable to legacy MSE.
`token_gate_mean`, `eta_mean` (mean effective per-token SGD coefficient),
`gradient_norm`, `relative_update_norm` and `inner_update_upstream` expose the
actual update path; increased update size alone does not establish recall gain.
Dynamic benefit still requires paired eta/eta=0 recall evaluation after training.

One-off submission and its durable job ledger:

```bash
CONFIG=configs/ablations/upstream_balanced.yaml NPROC=8 bash scripts/run_train.sh
```

The B200 single-GPU smoke must complete one finite-loss step with nonzero writer
updates; the eight-GPU job depends on `afterok` of this checked smoke. Both use
online W&B and job-ID-first log filenames. If submission fails, the launcher
stops immediately, preserves accepted IDs, and prints the exact retry command.

## Inference startup preparation (2026-10-28)

Warm a resident model before accepting user history; conversation reset keeps
loaded kernels while restoring fast weights to W0 and clearing memory/KV.

```python
model.eval()  # weights already loaded on the inference device/dtype
runtime = CausalEvaluationRuntime(model, prefill_inputs)
startup = runtime.warmup()  # isolated dummy sessions; no real history/QA
# Feed real positions after readiness, then runtime.reset() for a new user.
```

The reusable implementation is `runtime/warmup.py`. It exercises actual
allocator/TTT/pool/pre-fill/decode paths, including padded/empty-objective
updates, full and overflowing pools, and the longest active-window prefix.
Learned parameters, caller RNG and real conversation state are preserved.
Repeated calls reuse readiness for the same model/device/dtype/backends/eta/
budgets. Training never calls this inference preparation.

GigaSpeech and causal LongMemEval rollout invoke it once per process by
default and save startup cost separately in `predictions.warmup.json`.
Use `--no-warmup` only to retain the cold measurement/control path. Encoder,
TTS and checkpoint I/O are outside this preparation's scope.


Two fresh LAZY workers replay an identical real-history fixture three times
each, with independently reset memory/KV. The checked prepared run must retain
identical learned parameters/RNG and real-history memory, and have no measured
clock >=200ms. Startup time remains explicitly reported outside those clocks.

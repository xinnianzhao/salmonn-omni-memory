# Retained results

See [the three result tables](../0_results.md) for definitions, paired uncertainty,
question types, duration buckets, and limitations. Qwen scores use **1–5**.

```text
training/{full,fixed,replay}.json            original settings; paths normalized
gigaspeech/{full,fixed,replay}/metrics.json   eval497 aggregate/type scores
gigaspeech/*/paired_eta_vs_eta0.json          paired significance/descriptive stats
longmemeval/{full,fixed,replay}/metrics.json  original-length pilot100 scores
handoff_summary.json                       five-table-run per-ID numeric audit
provenance.json                            dataset IDs, artifact hashes, run paths
```

Replay LongMemEval metrics are preserved but were not added to the five-run
tables during this cleanup. Missing table cells are not zero scores.
No prediction text, reference answers, audio, or trained weights are included.
Original raw results remain at the relative artifact paths in provenance.
Checkpoint directories are relative to `${SALMONN_CHECKPOINT_ROOT}`, defaulting
to `checkpoints/runs`; the retained dated
experiment names have not changed. Checkpoint and manifest hashes still identify
the original bytes, not a newly trained run.
The original training manifest hash refers to its unsanitized local bytes;
published manifests normalize only upstream asset paths.

To regenerate the export in the original experiment workspace:

```bash
python scripts/export_results.py
```

Fresh experiments use the canonical `artifacts/eval` layout described in
[reproduction.md](../docs/reproduction.md); they do not replace these archival
statistics automatically.

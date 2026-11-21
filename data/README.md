# Data entry points

This directory only documents the final data files the training/evaluation
entry points consume, with a small sample for each format. The real files are
large (audio + precomputed timelines) and are produced by the companion data
pipeline repository
[salmonn-omni-memory-data](https://github.com/xinnianzhao/salmonn-omni-memory-data);
place them here (or point `configs/local.yaml` at them) before running.

The dataset interface supports **two data formats**, selected per record by the
`task` field. Both share the same turn layout (`user`, `user_path`,
`assistant`, `assistant_path`), so the same training entry consumes either.

## 1. GigaSpeech long-conversation format (`task: "conv_ttt"`)

Real two-speaker dialogues cut from GigaSpeech podcasts. The `conv_ttt` task
lifts the upstream `conv_v2` *total-duration* caps so multi-minute histories
fit in one sample; each individual audio chunk sent to the speech encoder is
still limited to 30 s. The history carries OSD-derived **overlap annotations**
that the pipeline used to decide **backchannel** vs **barge-in** turns; the
assistant playback is mixed back into the user channel (**echo**) during both
timeline extraction and training (`data.simple_mode_echo_ratio`).

Entry files (see `samples/`):

| File | Role |
|---|---|
| `<split>.query.repaired.json` | JSON array; one record per memory-QA query. `text` holds only the query turn; `metadata` carries QA provenance (evidence turns, taxonomy, leakage group, ...). |
| `<split>.memory_plan.jsonl` | One record per query: the full `old_turns` history used to materialize timelines. Turns may carry `real_overlap`, `overlap_type` (`user_barge_in`, `assist_barge_in`, `user_backchannel`, `assist_backchannel`), `real_overlap_transition`, `real_overlap_metadata`. |
| `<split>.timeline.jsonl` | Output manifest of `scripts/extract_timeline.py`: one line per sample pointing at the frozen-embedding timeline sidecar plus the exact RAW/HANDOFF/TTT token allocation. |

## 2. Synthetic multi-session format (`task: "conv_v2"`)

Final training data: ultra-long multi-session conversations (e.g.
ConversationChronicles) synthesized to audio with batch TTS, organized in the
upstream `conv_v2` layout. No overlap annotations; the upstream duration guards
(≤ 40 s per utterance, bounded total audio) remain active for this task. See
`samples/synthetic_conv_v2.json`.

## Preparing timelines

```bash
# materialize frozen-embedding timeline sidecars + manifest for a split
SPLIT=train PARTS=2 bash scripts/run_extract.sh
python scripts/merge_causal_timeline_manifests.py \
  --fragment-glob 'data/gigaspeech_long/fragments/train/part_*.jsonl' \
  --query-json data/gigaspeech_long/train.query.repaired.json \
  --expected-records 3902 \
  --output data/gigaspeech_long/train.timeline.jsonl
```

`audio_root/` placeholders in the samples stand for your local audio storage
root; the real files keep absolute paths.

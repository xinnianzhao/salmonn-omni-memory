# External dependencies and release prerequisites

This repository is an overlay, not a redistributable copy of its upstream models.

| Component | Role | Source/reference |
|---|---|---|
| SALMONN-Omni dev | Causal speech encoder, duplex data/token semantics, frozen base model | https://github.com/Yu-Doit/salmonn-omni-dev |
| video-SALMONN-S | Reference for chronological TTT updates and explicit memory compression | https://github.com/bytedance/SALMONN/tree/video-salmonn-S |
| LongMemEval | Long-history benchmark text | https://github.com/xiaowu0162/LongMemEval |
| GigaSpeech | Source speech corpus; custom dialogue/QA preparation is a separate project | Dataset access and original licensing apply |
| Llama / CosyVoice / WeText | Tokenizer/base language model and speech frontend assets | Exact local assets must be supplied separately |
| Qwen3-32B / vLLM | Local 1–5 judge service | Separate runtime and weights |

The source snapshots available in this workspace do not include usable Git
metadata, so **no upstream commit hash is invented**. The three retained training
manifests record SALMONN's content fingerprint
`04214d4e3e2fdf9acd054914b85cab2cae23215985f313fa0d2e3a343f0eb98f`.
The fingerprint implementation is `fingerprint_source_tree` in
`salmonn_omni_ttt/integration/upstream.py`; it includes relative paths and contents
of source `.py/.json/.yaml/.yml/.sh` files. This verifies a supplied snapshot but
does not identify an externally downloadable commit by itself. A current upstream
HEAD is not guaranteed to reproduce that snapshot.

Before claiming a fully reproducible public release, supply/identify that exact
upstream snapshot and the base SALMONN checkpoint/architecture, choose a project
license, and arrange permitted access to the custom GigaSpeech QA/audio and
trained memory checkpoints. Preserve upstream licenses/notices when distributing
dependencies. The custom TTS client/server and prompt voice used to generate
LongMemEval audio are separate assets (see data.md). They are not claimed to be
part of the official benchmark or bundled with this source release.

The source archive contains no third-party model weights, environment binaries,
raw conversations, generated answer text, API credentials, or site-specific
activation scripts. Statistical result files and scientific configurations are
included; raw local experiment outputs are intentionally retained outside Git.

"""Lazy construction of model, dataset, and collator from the upstream checkout."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

from ..config import ExperimentConfig
from ..data import (
    DynamicAudioPaddingCollator,
    TimelineAwareCollator,
    TimelineSidecarDataset,
)
from .cosyvoice_compat import install_dataset_speech_token_compat


class AttributeNamespace:
    def __init__(self, values: Mapping[str, Any]) -> None:
        for key, value in values.items():
            setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


@dataclass
class UpstreamComponents:
    tokenizer: Any
    model: Any
    train_dataset: Any
    eval_dataset: Any
    data_collator: Any
    source_fingerprint: str


def _load_upstream_module(module_name: str, path: Path) -> Any:
    """Load an upstream file without occupying a third-party package name."""

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    return module


def fingerprint_source_tree(source_dir: str) -> str:
    root = Path(source_dir).expanduser().resolve()
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".json", ".yaml", ".yml", ".sh"}
        and "__pycache__" not in path.parts
    )
    for path in files:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        with path.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    return digest.hexdigest()


def _dataset_uses_conv_ttt(path: str) -> bool:
    """Inspect task labels without constructing or changing upstream data."""

    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as stream:
        rows = json.load(stream)
    if not isinstance(rows, list):
        raise TypeError("The upstream dataset must be a JSON array")
    return any(
        isinstance(row, Mapping) and row.get("task") == "conv_ttt" for row in rows
    )


def _load_architecture_arguments(config: ExperimentConfig) -> tuple:
    path = Path(config.upstream.architecture_config).expanduser().resolve()
    with path.open("r", encoding="utf-8") as stream:
        values = json.load(stream)
    model_values: Dict[str, Any] = dict(values["model_args"])
    data_values: Dict[str, Any] = dict(values["data_args"])
    if config.upstream.base_model:
        model_values["model_name_or_path"] = str(
            Path(config.upstream.base_model).expanduser().resolve()
        )
    if config.model.tts_loss_weight is not None:
        # This controls the upstream CosyVoice connector term in the outer
        # objective; memory inner losses are configured independently.
        model_values["tts_loss_weight"] = float(config.model.tts_loss_weight)
    model_values["ckpt_path"] = str(
        Path(config.upstream.checkpoint).expanduser().resolve()
    )
    model_values["enc_path"] = None
    data_values["dataset_dir"] = config.data.dataset_dir
    data_values["max_seq_len"] = config.data.uncompressed_history_tokens
    # Keep query/target construction and offline history extraction on the
    # same simple-mode acoustic policy.  This is a deterministic gain, not the
    # upstream random-echo augmentation configured below.
    data_values["simple_mode_echo_ratio"] = (
        config.data.simple_mode_echo_ratio
    )
    # conv_v2 reserves 35 seconds internally before appending another turn.
    # This construction allowance is separate from the semantic raw window;
    # the adapter still sends at most 30 seconds to each encoder invocation.
    data_values["max_audio_len"] = (
        int(math.ceil(config.data.raw_audio_safety_seconds)) + 35
    )
    # Memory training must not depend on unavailable augmentation
    # corpora or inject random acoustic changes into a gradient-chain audit.
    data_values["rev_noise_ratio"] = 0.0
    data_values["random_echo"] = False
    data_values["random_echo_v2"] = False
    data_values["barge_in_ratio"] = 0.0
    data_values["flexible_conv"] = False
    empty_auxiliary_data = (
        Path(__file__).resolve().parents[2] / "configs/empty_auxiliary_data.json"
    )
    data_values["context_independent_barge_in_data"] = str(empty_auxiliary_data)
    data_values["backchanneling_data"] = str(empty_auxiliary_data)
    data_values["lhotse_fbank"] = model_values.get("speech_encoder_type") in {
        "zipformer2",
        "transformer",
        "transformer_v2",
    }
    return AttributeNamespace(model_values), AttributeNamespace(data_values)


@contextlib.contextmanager
def _allow_missing_dns_augmentation_table() -> Any:
    """Make the optional ByteDance DNS augmentation table import-safe."""

    import pandas as pd

    original_read_csv = pd.read_csv

    def read_csv_with_optional_dns_table(
        filepath_or_buffer: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        missing_table = (
            "/mnt/bn/audio-visual-llm-data3/datasets/DNS/RIR_table_simple.csv"
        )
        if str(filepath_or_buffer) == missing_table:
            names = kwargs.get("names") or [
                "wavfile",
                "channel",
                "T60_WB",
                "C50_WB",
                "isRealRIR",
            ]
            return pd.DataFrame(columns=names)
        return original_read_csv(filepath_or_buffer, *args, **kwargs)

    pd.read_csv = read_csv_with_optional_dns_table
    try:
        yield
    finally:
        pd.read_csv = original_read_csv


@contextlib.contextmanager
def _use_local_wetext_snapshot(model_dir: str | None) -> Any:
    """Resolve CosyVoice's WeText frontend without contacting ModelScope.

    The current CosyVoice runtime constructs ``wetext.Normalizer`` without
    paths, which otherwise calls ``snapshot_download`` once per normalizer and
    rank.  Patch only WeText's private resolver while the upstream model and
    dataset frontends are constructed; the normalizer itself remains unchanged.
    """

    if not model_dir:
        yield
        return

    root = Path(model_dir).expanduser().resolve()
    required = (
        root / "zh/tn/tagger.fst",
        root / "zh/tn/verbalizer.fst",
        root / "en/tn/tagger.fst",
        root / "en/tn/verbalizer.fst",
    )
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            "The local WeText snapshot is incomplete: " + ", ".join(missing)
        )

    try:
        import wetext.wetext as wetext_implementation
    except ImportError:
        # Older CosyVoice runtimes use WeTextProcessing directly and never
        # import this package, so preserve their existing frontend behavior.
        yield
        return

    original_snapshot_download = wetext_implementation.snapshot_download

    def local_snapshot_download(repo_id: str, *args: Any, **kwargs: Any) -> str:
        if repo_id == "pengzhendong/wetext":
            return str(root)
        return original_snapshot_download(repo_id, *args, **kwargs)

    wetext_implementation.snapshot_download = local_snapshot_download
    try:
        print(f"Using local WeText snapshot: {root}", flush=True)
        yield
    finally:
        wetext_implementation.snapshot_download = original_snapshot_download


def build_upstream_components(config: ExperimentConfig) -> UpstreamComponents:
    if config.data.answer_source == "text":
        return _build_text_qa_components(config)
    source_dir = str(Path(config.upstream.source_dir).expanduser().resolve())
    before = fingerprint_source_tree(source_dir)
    sys.dont_write_bytecode = True
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)

    upstream_utils = _load_upstream_module(
        "_salmonn_omni_upstream_utils",
        Path(source_dir) / "utils.py",
    )
    with _allow_missing_dns_augmentation_table():
        upstream_datasets = _load_upstream_module(
            "_salmonn_omni_upstream_datasets",
            Path(source_dir) / "datasets.py",
        )
    model_args, data_args = _load_architecture_arguments(config)
    patched_cosyvoice_modules = []
    if config.upstream.cosyvoice_model:
        for module in (upstream_utils, upstream_datasets):
            original_cosyvoice = module.CosyVoice2

            def configured_cosyvoice(
                _unused_path: str,
                *args: Any,
                _original: Any = original_cosyvoice,
                **kwargs: Any,
            ) -> Any:
                return _original(
                    str(Path(config.upstream.cosyvoice_model).expanduser().resolve()),
                    *args,
                    **kwargs,
                )

            patched_cosyvoice_modules.append((module, original_cosyvoice))
            module.CosyVoice2 = configured_cosyvoice
    train_uses_conv_ttt = _dataset_uses_conv_ttt(config.data.dataset_dir)
    eval_dataset_path = (
        config.evaluation.dataset_path or config.data.dataset_dir
        if config.evaluation.enabled
        else config.data.dataset_dir
    )
    eval_uses_conv_ttt = (
        config.evaluation.enabled and _dataset_uses_conv_ttt(eval_dataset_path)
    )
    uses_conv_ttt = train_uses_conv_ttt or eval_uses_conv_ttt
    # The vendored upstream datasets.py natively supports both data formats:
    # ``conv_v2`` (bounded synthetic conversations) and ``conv_ttt``
    # (GigaSpeech long conversations without the total-duration caps).
    dataset_class = upstream_datasets.SALMONN_omni_Dataset
    try:
        # Both upstream constructors allocate a CosyVoice frontend. Keep the
        # local resolver active until model and dataset construction completes.
        with _use_local_wetext_snapshot(config.upstream.wetext_model):
            tokenizer, model = upstream_utils.load_model(model_args, data_args)
            upstream_dataset = dataset_class(model_args, data_args, tokenizer)
            tts_loss_enabled = float(model_args.tts_loss_weight) != 0.0
            if install_dataset_speech_token_compat(
                upstream_dataset,
                enabled=tts_loss_enabled,
            ):
                print(
                    "Configured project-local SALMONN/CosyVoice dataset adapter "
                    f"(tts_loss_enabled={tts_loss_enabled})",
                    flush=True,
                )
    finally:
        for module, original_cosyvoice in patched_cosyvoice_modules:
            module.CosyVoice2 = original_cosyvoice
    dataset = upstream_dataset
    if config.data.timeline_input == 'streaming':
        from ..data.streaming import StreamingQADataset
        dataset = StreamingQADataset(upstream_dataset, config.data.stream_manifest,
                                     clock_delta=float(data_args.delta))
    elif config.data.timeline_manifest:
        dataset = TimelineSidecarDataset(
            upstream_dataset,
            config.data.timeline_manifest,
            audio_chunk_seconds=config.data.audio_chunk_seconds,
        )
    eval_dataset = None
    if config.evaluation.enabled:
        eval_dataset_path = (
            config.evaluation.dataset_path or config.data.dataset_dir
        )
        eval_timeline_manifest = (
            config.evaluation.timeline_manifest or config.data.timeline_manifest
        )
        if (
            Path(eval_dataset_path).expanduser().resolve()
            == Path(config.data.dataset_dir).expanduser().resolve()
        ):
            eval_upstream_dataset = upstream_dataset
        else:
            eval_upstream_dataset = copy.copy(upstream_dataset)
            with Path(eval_dataset_path).expanduser().resolve().open(
                "r", encoding="utf-8"
            ) as stream:
                eval_rows = json.load(stream)
            if not isinstance(eval_rows, list):
                raise TypeError("The evaluation dataset must be a JSON array")
            eval_upstream_dataset.data = eval_rows
        if config.data.timeline_input == 'streaming':
            eval_dataset = StreamingQADataset(eval_upstream_dataset, eval_timeline_manifest,
                                              clock_delta=float(data_args.delta))
        else:
            eval_dataset = TimelineSidecarDataset(
                eval_upstream_dataset,
                eval_timeline_manifest,
                audio_chunk_seconds=config.data.audio_chunk_seconds,
            )
    upstream_collator = DynamicAudioPaddingCollator(
        upstream_utils.Collator(debug=False)
    )
    collator = TimelineAwareCollator(
        upstream_collator,
        config.model.hidden_size,
        audio_chunk_seconds=config.data.audio_chunk_seconds,
        audio_feature_frames_per_second=config.data.audio_feature_frames_per_second,
        raw_audio_safety_seconds=config.data.raw_audio_safety_seconds,
        allow_unbounded_audio=uses_conv_ttt,
        tokenizer=tokenizer,
    )

    after = fingerprint_source_tree(source_dir)
    if after != before:
        raise RuntimeError(
            "The upstream source tree changed while components were built"
        )
    return UpstreamComponents(
        tokenizer=tokenizer,
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        source_fingerprint=before,
    )


def _build_text_qa_components(config):
    """Text QA: frozen acoustic backbone; gold answers are never in the stream."""
    from transformers import Trainer  # Import HF before upstream datasets.py.
    from scripts.extract_timeline import install_disabled_cosyvoice_import
    from ..data.text_qa import TextAnswerDataset, TextTimelineCollator
    source = Path(config.upstream.source_dir).resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    install_disabled_cosyvoice_import()
    if config.upstream.checkpoint_loader == 'native_context':
        # Reuse the full-history baseline's *strict* native backbone loader,
        # not its trained weights or baseline adapter. This preserves Llama
        # 3.1 RoPE and verifies every active speech/adapter/LLM tensor.
        from .long_context import load_native_context_backbone
        architecture = json.loads(Path(config.upstream.architecture_config).read_text())
        original = architecture['model_args']['backbone_setting']
        if original[0] != 'lora' or len(original) != 4:
            raise ValueError('Expected the source SALMONN LoRA architecture')
        tokenizer, model = load_native_context_backbone(dict(
            upstream_source=str(source), checkpoint=config.upstream.checkpoint,
            tokenizer=config.upstream.base_model,
            architecture=config.upstream.architecture_config,
            max_sequence_length=config.model.max_position_embeddings,
            original_lora=original[1:]))
    else:
        utils = _load_upstream_module("_salmonn_text_qa_utils", source / "utils.py")
        model_args, data_args = _load_architecture_arguments(config)
        model_args.speech_synthesizer_type = "none"
        tokenizer, model = utils.load_model(model_args, data_args)
    from ..data.streaming import StreamingQADataset
    streaming = config.data.timeline_input == 'streaming'
    wrapper = StreamingQADataset if streaming else TimelineSidecarDataset
    # Metadata-only DDP indexing must use the same acoustic clock as inference.
    wrapper_kwargs = ({'clock_delta': float(json.loads(Path(config.upstream.architecture_config).read_text())['data_args']['delta'])}
                      if streaming else {})
    train = wrapper(TextAnswerDataset(config.data.dataset_dir, tokenizer),
                    config.data.stream_manifest if streaming else config.data.timeline_manifest,
                    **wrapper_kwargs)
    evaluation = None
    if config.evaluation.enabled:
        evaluation = wrapper(
            TextAnswerDataset(config.evaluation.dataset_path, tokenizer),
            config.evaluation.timeline_manifest, **wrapper_kwargs)
    return UpstreamComponents(tokenizer, model, train, evaluation, TextTimelineCollator(),
                              fingerprint_source_tree(str(source)))

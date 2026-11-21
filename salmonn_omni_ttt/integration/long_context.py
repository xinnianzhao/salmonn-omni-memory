"""Strict native-context SALMONN loading shared by baseline and TTT training."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from .upstream import AttributeNamespace, _load_upstream_module


def decoder_config_values(checkpoint_config: dict) -> dict:
    """Undo only SALMONN's appended vocabulary rows, never Llama 3.1 RoPE."""
    values = dict(checkpoint_config)
    tokens = values["salmonn_special_tokens"]
    if tokens != ["<|audio_pad|>", "<|think|>", "<|end_of_speech|>"]:
        raise ValueError("Unsupported multimodal special-token layout")
    base = int(values["salmonn_base_embedding_num"])
    if int(values["vocab_size"]) != base + len(tokens):
        raise ValueError("Checkpoint vocabulary layout mismatch")
    if int(values["salmonn_special_token_start_id"]) != base:
        raise ValueError("Checkpoint special-token offset mismatch")
    values["vocab_size"] = base
    values["use_cache"] = False
    return values


def load_native_context_backbone(settings, *, audit_only=False):
    """Use upstream architecture/encoder, then load all active tensors exactly.

    The checkpoint is an unmerged SALMONN+PEFT state, not a bare HF Llama.
    Calling AutoModel.from_pretrained on it would silently miss PEFT/connector
    keys. Build upstream's native layout and require complete shape/key coverage.
    Only the explicitly disabled synthesizer/LLM-to-TTS tensors are omitted.
    """
    from transformers import AutoTokenizer, LlamaConfig
    from safetensors import safe_open
    from scripts.extract_timeline import install_disabled_cosyvoice_import
    # This baseline has no TTS objective/connector. Fail if any constructor
    # unexpectedly tries to instantiate the synthesizer, rather than downloading.
    install_disabled_cosyvoice_import()
    # Trainer must already be imported before adding upstream's datasets.py path.
    source = Path(settings["upstream_source"]).resolve()
    sys.dont_write_bytecode = True
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    upstream = _load_upstream_module("_salmonn_long_context_utils", source / "utils.py")
    model_class = upstream.Llama_SALMONN_omni
    root = Path(settings["checkpoint"]).resolve()
    saved_config = json.loads((root / "config.json").read_text())
    config = LlamaConfig.from_dict(decoder_config_values(saved_config))
    if int(settings["max_sequence_length"]) > config.max_position_embeddings:
        raise ValueError("Requested sequence budget exceeds checkpoint context")
    tokenizer = AutoTokenizer.from_pretrained(settings["tokenizer"], local_files_only=True, padding_side="right")
    # The local tokenizer may already contain a prefix of SALMONN's added
    # tokens. Accept it only when IDs exactly match the checkpoint layout.
    if not config.vocab_size <= len(tokenizer) <= saved_config["vocab_size"]:
        raise ValueError("Base tokenizer vocabulary differs from checkpoint embeddings")
    if tokenizer.vocab_size != saved_config["salmonn_tokenizer_vocab_size"]:
        raise ValueError("Core tokenizer vocabulary differs from checkpoint")
    for i in range(len(tokenizer) - config.vocab_size):
        if tokenizer.convert_ids_to_tokens(config.vocab_size + i) != saved_config["salmonn_special_tokens"][i]:
            raise ValueError("Pre-existing tokenizer additions do not match checkpoint")

    # Replace factories only in our private upstream module, never source files
    # or global Transformers classes. No old Llama-3 weights/config are loaded.
    upstream.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
    upstream.Llama_SALMONN_omni = SimpleNamespace(from_pretrained=lambda *a, **kw: model_class._from_config(
        config, torch_dtype=torch.bfloat16,
        attn_implementation="eager" if audit_only else "flash_attention_2"))
    architecture = json.loads(Path(settings["architecture"]).read_text())
    model_values = dict(architecture["model_args"])
    model_values.update(model_name_or_path=str(root), ckpt_path=None, enc_path=None,
                        speech_synthesizer_type="none", tts_loss_weight=0.0,
                        speech_encoder_trainable=False, simple_mode=True,
                        backbone_setting=["lora", *map(str, settings["original_lora"])])
    data_values = dict(architecture["data_args"])
    # TEST INTERFACE: metadata-only shape audit allocates no checkpoint weights.
    with torch.device("meta") if audit_only else nullcontext():
        tokenizer, model = upstream.load_model(AttributeNamespace(model_values), AttributeNamespace(data_values))
    for i, token in enumerate(saved_config["salmonn_special_tokens"]):
        if tokenizer.convert_tokens_to_ids(token) != saved_config["salmonn_special_token_start_id"] + i:
            raise ValueError(f"Special token ID mismatch: {token}")
    if len(tokenizer) != saved_config["vocab_size"]:
        raise ValueError("Final tokenizer/checkpoint vocabulary mismatch")

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    target = model.state_dict()
    missing = set(target) - set(index)
    extra = {k for k in index if k not in target and not k.startswith(("cosy.", "llm_syn_proj."))}
    if missing or extra:
        raise ValueError(f"Checkpoint layout mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}")
    loaded = set()
    for shard in sorted(set(index.values())):
        weights = {}
        with safe_open(str(root / shard), framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if key not in target:
                    continue
                shape = stream.get_slice(key).get_shape()
                if tuple(shape) != tuple(target[key].shape):
                    raise ValueError(f"Checkpoint shape mismatch: {key}: {shape} != {target[key].shape}")
                loaded.add(key)
                if not audit_only:
                    weights[key] = stream.get_tensor(key)
        model.load_state_dict(weights, strict=False)
        loaded.update(weights)
        del weights
    if loaded != set(target):
        raise ValueError("Checkpoint shards did not load every active tensor")
    print(f"Strict checkpoint coverage: {len(loaded)} active tensors; only TTS tensors omitted", flush=True)
    if audit_only:
        return {"active_tensors": len(loaded), "native_context": config.max_position_embeddings,
                "rope_scaling": config.rope_scaling, "special_tokens": saved_config["salmonn_special_tokens"]}
    del target
    # Keep the original adapter intact here. TTT installs its own `memory`
    # LoRA; the no-TTT baseline installs `baseline` below. Neither path may
    # accidentally inherit the other experiment's trainable adapter.
    return tokenizer, model


def load_full_context_model(settings, *, audit_only=False):
    """BASELINE: native-context backbone followed by a fresh baseline LoRA."""
    from peft import LoraConfig, TaskType, get_peft_model
    loaded = load_native_context_backbone(settings, audit_only=audit_only)
    if audit_only:
        return loaded
    tokenizer, model = loaded
    # Match TTT's trainable backbone capacity: merge source LoRA, then train a
    # fresh q/v LoRA. 'baseline' is a normal PEFT adapter, not a memory module.
    decoder = model.model.merge_and_unload()
    model.requires_grad_(False)
    model.model = get_peft_model(decoder, LoraConfig(
        r=int(settings["lora_rank"]), lora_alpha=int(settings["lora_alpha"]),
        lora_dropout=float(settings["lora_dropout"]), target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM), adapter_name="baseline")
    model.backbone_setting = ["lora", str(settings["lora_rank"]), str(settings["lora_alpha"]), str(settings["lora_dropout"])]
    model.config.use_cache = False
    tokenizer.pad_token = tokenizer.eos_token
    trainable = [n for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".baseline." not in n or "lora_" not in n for n in trainable):
        raise ValueError("Unexpected trainable parameters in no-TTT baseline")
    return tokenizer, model, trainable


def restore_baseline_adapter(decoder, adapter_dir, settings):
    """Strictly restore every trained LoRA tensor; never leave random adapters.

    PEFT strips the adapter name when saving. Map only that documented suffix;
    reject missing/unexpected tensors rather than a permissive full-model load.
    """
    from safetensors.torch import load_file
    root = Path(adapter_dir)
    config = json.loads((root / "adapter_config.json").read_text())
    expected_config = {"r": int(settings["lora_rank"]),
                       "lora_alpha": int(settings["lora_alpha"]),
                       "lora_dropout": float(settings["lora_dropout"]),
                       "peft_type": "LORA", "bias": "none"}
    if any(config.get(k) != v for k, v in expected_config.items()):
        raise ValueError("Saved adapter configuration differs from training manifest")
    if set(config["target_modules"]) != {"q_proj", "v_proj"}:
        raise ValueError("Unexpected baseline adapter targets")
    targets = {name.replace(".baseline.weight", ".weight"): parameter
               for name, parameter in decoder.named_parameters()
               if ".baseline." in name and "lora_" in name}
    saved = load_file(str(root / "adapter_model.safetensors"), device="cpu")
    if not targets or saved.keys() != targets.keys():
        raise ValueError(f"Adapter coverage mismatch: missing={sorted(targets.keys()-saved.keys())}, "
                         f"unexpected={sorted(saved.keys()-targets.keys())}")
    for key, tensor in saved.items():
        if tensor.shape != targets[key].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid saved adapter tensor: {key}")
    with torch.no_grad():
        for key, tensor in saved.items():
            targets[key].copy_(tensor)
    decoder.set_adapter("baseline")
    return len(saved)


def load_trained_full_context_model(checkpoint_dir):
    """Reconstruct the trained baseline from its saved manifest and tokenizer."""
    # Upstream contains a datasets.py; import HF first to avoid shadowing it.
    from transformers import Trainer  # noqa: F401
    root = Path(checkpoint_dir).resolve()
    manifest = json.loads((root / "run_manifest.json").read_text())
    if manifest["experiment"] != "no_ttt_full_context_qa" or manifest["smoke"]:
        raise ValueError("Expected a trained full-context baseline checkpoint")
    settings = dict(manifest["settings"])
    source_config = json.loads((Path(settings["checkpoint"]) / "config.json").read_text())
    if source_config != manifest["checkpoint_config"]:
        raise ValueError("Source model configuration changed since training")
    # Use the exact saved tokenizer rather than relying on a mutable alias.
    settings["tokenizer"] = str(root / "tokenizer")
    tokenizer, model, _ = load_full_context_model(settings)
    count = restore_baseline_adapter(model.model, root / "adapter/baseline", settings)
    model.requires_grad_(False).eval()
    model.gradient_checkpointing_disable()
    print(f"Strict trained baseline adapter coverage: {count} tensors", flush=True)
    return tokenizer, model, manifest

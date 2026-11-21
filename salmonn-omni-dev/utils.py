
import sys
import time
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from peft import LoraConfig, TaskType, get_peft_model

from dist_utils import is_main_process
from models.modeling_llama_salmonn_omni import Llama_SALMONN_omni

from cosyvoice.cli.cosyvoice import CosyVoice2


def _load_state_dict_from_path(ckpt_path):
    ckpt_path = Path(ckpt_path)

    def _load_single_file(path: Path):
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(path))
        return torch.load(str(path), map_location="cpu")

    def _extract_model_state(obj):
        if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        return obj

    if ckpt_path.is_file():
        return _extract_model_state(_load_single_file(ckpt_path))

    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")

    safetensors_path = ckpt_path / "model.safetensors"
    pytorch_bin_path = ckpt_path / "pytorch_model.bin"
    if safetensors_path.exists():
        return _extract_model_state(_load_single_file(safetensors_path))
    if pytorch_bin_path.exists():
        return _extract_model_state(_load_single_file(pytorch_bin_path))

    # Support HF sharded checkpoints via index json.
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = ckpt_path / index_name
        if not index_path.exists():
            continue
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_files = sorted(set(index_data["weight_map"].values()))
        merged_state_dict = {}
        for shard_file in shard_files:
            shard_state_dict = _extract_model_state(_load_single_file(ckpt_path / shard_file))
            merged_state_dict.update(shard_state_dict)
        return merged_state_dict

    raise FileNotFoundError(
        f"No supported checkpoint files found under directory: {ckpt_path}. "
        "Expected one of model.safetensors / pytorch_model.bin / *.index.json."
    )


def setup_logger():
    logging.basicConfig(
        level=logging.INFO if is_main_process() else logging.WARN,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )


def _get_decoder_embed_tokens(model):
    if getattr(model, "backbone_setting", [None])[0] == "lora":
        return model.model.model.embed_tokens
    return model.model.embed_tokens


def _compute_fixed_latent_embed_std(model):
    embed_tokens = _get_decoder_embed_tokens(model)
    base_embed = getattr(embed_tokens, "original_embedding", embed_tokens)
    return base_embed.weight.detach().float().std().clamp(min=1e-6)


def load_model(model_args, data_args):
    if data_args.template in ("short", "short_v2") and model_args.get("add_duplex_head", False):
        raise ValueError(f"template={data_args.template} is not compatible with add_duplex_head")

    if model_args.backbone == "llama3":
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            padding_side="right",
            # use_fast=False
        )
        if data_args.template == "short_v2":
            base_special_tokens = [
                "<|audio_pad|>",
                "<|listen|>",
                "<|speak|>",
                "<|clause_sep|>",
                "<|end_of_clause|>",
                "<|end_of_speech|>",
            ]
        else:
            base_special_tokens = ["<|audio_pad|>", "<|think|>"]
        if data_args.template == "short":
            base_special_tokens = ["<|audio_pad|>", "<|listen|>", "<|speak|>", "<|think|>"]
        tokenizer.add_tokens(base_special_tokens)
        tokenizer.audio_pad_token_id = 128256
        tokenizer.audio_pad_token = "<|audio_pad|>"
        if data_args.template in ("short", "short_v2"):
            tokenizer.listen_token = "<|listen|>"
            tokenizer.speak_token = "<|speak|>"
        if data_args.template != "short_v2":
            tokenizer.think_token = "<|think|>"
        if data_args.template == "short_v2":
            tokenizer.clause_sep_token = "<|clause_sep|>"
            tokenizer.end_of_clause_token = "<|end_of_clause|>"
            tokenizer.end_of_speech_token = "<|end_of_speech|>"
        if model_args.get("add_eor_token", False):
            tokenizer.add_tokens(["<|end_of_reasoning|>"])
            tokenizer.eor_token = "<|end_of_reasoning|>"
        if data_args.template != "short_v2" and model_args.get("add_clause_sep_token", False):
            tokenizer.add_tokens(["<|clause_sep|>"])
            tokenizer.clause_sep_token = "<|clause_sep|>"
        if model_args.get("latent_accumulate", False) or model_args.get(
            "latent_accumulate_interleave", False
        ):
            tokenizer.add_tokens(["<|latent_embed|>"])
            tokenizer.latent_embed_token = "<|latent_embed|>"
        if model_args.get("add_reason_level_head", False):
            tokenizer.add_tokens(["<|reason_level_none|>", "<|reason_level_high|>"])
            tokenizer.reason_level_none_token = "<|reason_level_none|>"
            tokenizer.reason_level_high_token = "<|reason_level_high|>"
        if data_args.template != "short_v2" and model_args.get("add_end_of_speech", False):
            tokenizer.add_tokens(["<|end_of_speech|>"])
            tokenizer.end_of_speech_token = "<|end_of_speech|>"

        model = Llama_SALMONN_omni.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=model_args.attn_implementation
        )
        for name, param in model.named_parameters():
            param.requires_grad = False

    if data_args.template in ("default", "short", "short_v2"):
        model.template = data_args.template
        model.audio_pad_token_id = 128256
        if data_args.template == "short_v2":
            emb_num = 6
        else:
            emb_num = 4 if data_args.template == "short" else 2
        if model_args.get("add_eor_token", False):
            emb_num += 1
        if data_args.template != "short_v2" and model_args.get("add_clause_sep_token", False):
            emb_num += 1
        if (
            model_args.get("latent_accumulate_interleave", False)
            and model_args.get("use_init_latent_embed", False)
        ):
            emb_num += 1
        if model_args.get("add_reason_level_head", False):
            emb_num += 2
        if data_args.template != "short_v2" and model_args.get("add_end_of_speech", False):
            emb_num += 1
        model.add_learnable_embeddings(emb_num)

    model.backbone_setting = model_args.backbone_setting
    if model_args.backbone_setting[0] == "lora":
        model.model = get_peft_model(
            model.model,
            LoraConfig(
                r=int(model_args.backbone_setting[1]),
                lora_alpha=int(model_args.backbone_setting[2]),
                lora_dropout=float(model_args.backbone_setting[3]),
                target_modules=["q_proj", "v_proj"],
                task_type=TaskType.CAUSAL_LM,
            ),
        )
        model.model.embed_tokens.additional_embedding.requires_grad_(True)

    model.speech_encoder_type = model_args.speech_encoder_type
    if model_args.speech_encoder_type == "mamba":
        from stream_zf.mamba import MambaEncoder
        from stream_zf.model import MultiKDModel
        from stream_zf.scaling import ScheduledFloat
        from stream_zf.subsampling import Conv2dSubsampling

        def _to_int_tuple(s: str):
            return tuple(map(int, s.split(",")))

        encoder_embed = Conv2dSubsampling(
            in_channels=80,
            out_channels=_to_int_tuple("192,256,384,512,384,256")[0],
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        )

        encoder = MambaEncoder(
            exp_factor=2,
            d_model=2048,
            n_layer=32,
            fused_add_norm=False,
            rms_norm=False,
            residual_in_fp32=True,
            bidirectional=False,
            d_intermediate=2048,
        )
        encoder_dim = 2048

        model.speech_encoder = MultiKDModel(
            encoder_embed=encoder_embed,
            encoder=encoder,
            encoder_dim=encoder_dim,
            use_beats=True,
            use_ecapa=False,
            use_whisper=True,
            whisper_dim=1280,
            speaker_input_idx=-1,
            mvq_KD=False,
            use_subsampled_output=True,
            delta_t=6,
            use_mamba=True,
            whisper_init=False,
            whisper_chunk_size=1
        )

        model.load_state_dict(torch.load(model_args.enc_path, map_location="cpu")["model"], strict=False)

    elif model_args.speech_encoder_type == "transformer_v2":
        from models.streaming_transformer_encoder_v2.audio_encoder import AttributeDict, CausalAudioEncoder

        speech_encoder_params = AttributeDict()
        speech_encoder_params.causal = True
        speech_encoder_params.encoder_dim = 1280
        speech_encoder_params.num_layers = 22
        speech_encoder_params.use_flash_attention = 1
        speech_encoder_params.attention_dropout = 0.1
        speech_encoder_params.num_heads = 16
        speech_encoder_params.subsampling_factor = 2
        speech_encoder_params.feature_dim = 128

        model.speech_encoder = CausalAudioEncoder(
            config=speech_encoder_params,
            num_mels=speech_encoder_params.feature_dim,
        )
        model.speech_encoder.encoder_dim = 1280

        if model_args.enc_path is not None:
            model.speech_encoder.load_state_dict(torch.load(model_args.enc_path, map_location="cpu")["model"], strict=False)
        
    if not model_args.speech_encoder_trainable:
        for name, param in model.speech_encoder.named_parameters():
            param.requires_grad = False

    model.ln_speech = nn.LayerNorm(model.speech_encoder.encoder_dim)

    model.speech_enc_llm_proj_setting = model_args.speech_enc_llm_proj_setting
    model.speech_enc_llm_proj = nn.Sequential(
        nn.Linear(model.speech_encoder.encoder_dim * int(model_args.speech_enc_llm_proj_setting[0]), int(model_args.speech_enc_llm_proj_setting[1])),
        nn.ReLU(),
        nn.Linear(int(model_args.speech_enc_llm_proj_setting[1]), model.config.hidden_size)
    )

    model.add_assist_stream = model_args.add_assist_stream
    model.simple_mode = model_args.get("simple_mode", False)

    model.speech_synthesizer_type = model_args.speech_synthesizer_type
    model.tts_loss_weight = model_args.tts_loss_weight
    if model_args.speech_synthesizer_type == "cosy":
        model.cosy = CosyVoice2('/mnt/bn/audio-visual-llm-data6/ckpts/CosyVoice2-0.5B', load_jit=False, load_trt=False).model

        for param in model.cosy.flow.parameters():
            param.requires_grad = False
        for param in model.cosy.hift.parameters():
            param.requires_grad = False

        model.cosy.llm.text_chunk = 4
        model.cosy.llm.audio_chunk = 12
        model.cosy.llm.only_streaming_training = True

        model.llm_syn_proj = nn.Sequential(
            nn.Linear(model.config.hidden_size, 2048),
            nn.ReLU(),
            nn.Linear(2048, model.cosy.llm.llm_input_size),
            nn.LayerNorm(model.cosy.llm.llm_input_size)
        )

        model.embed_layer_idx = -1

    model.lazy_encode = model_args.get("lazy_encode", False)
    if model.lazy_encode:
        model.need_encode = True

    autocast_dtype = model_args.get("autocast_dtype", "float16")
    if autocast_dtype == "bfloat16":
        model.autocast_dtype = torch.bfloat16
    elif autocast_dtype == "float16":
        model.autocast_dtype = torch.float16

    if data_args.template != "short_v2":
        model.think_token_id = tokenizer.convert_tokens_to_ids("<|think|>")
    if data_args.template in ("short", "short_v2"):
        model.listen_token_id = tokenizer.convert_tokens_to_ids("<|listen|>")
        model.speak_token_id = tokenizer.convert_tokens_to_ids("<|speak|>")
    if data_args.template == "short_v2":
        model.clause_sep_token_id = tokenizer.convert_tokens_to_ids("<|clause_sep|>")
        model.end_of_clause_token_id = tokenizer.convert_tokens_to_ids("<|end_of_clause|>")
        model.end_of_speech_token_id = tokenizer.convert_tokens_to_ids("<|end_of_speech|>")
    if data_args.template != "short_v2" and model_args.get("add_end_of_speech", False):
        model.end_of_speech_token_id = tokenizer.convert_tokens_to_ids("<|end_of_speech|>")
    if model_args.get("add_reason_level_head", False):
        model.reason_level_none_token_id = tokenizer.convert_tokens_to_ids("<|reason_level_none|>")
        model.reason_level_high_token_id = tokenizer.convert_tokens_to_ids("<|reason_level_high|>")
    model.latent_reason_use_question = model_args.get("latent_reason_use_question", False)
    model.latent_asr = model_args.get("latent_asr", False)
    model.latent_pad_with_ellipsis = model_args.get("latent_pad_with_ellipsis", False)
    model.latent_target_interpolate = model_args.get("latent_target_interpolate", False)
    model.latent_target_interpolate_actual_count = model_args.get(
        "latent_target_interpolate_actual_count", False
    )
    model.latent_head_layer = int(model_args.get("latent_head_layer", -1))
    latent_distribution = str(model_args.get("latent_distribution", "") or "").lower()
    if latent_distribution in ("", "auto"):
        latent_distribution = "edl" if model_args.get("use_edl_loss", False) else "gaussian"
    if latent_distribution not in ("gaussian", "edl", "dirichlet"):
        raise ValueError(f"Unsupported latent_distribution: {latent_distribution}")
    model.latent_distribution = latent_distribution

    model.latent_accumulate = model_args.get("latent_accumulate", False)
    model.latent_accumulate_interleave = model_args.get(
        "latent_accumulate_interleave", False
    )
    model.use_init_latent_embed = model_args.get("use_init_latent_embed", False)
    model.latent_freq = int(model_args.get("latent_freq", 1))
    model.latent_split_n = int(model_args.get("latent_split_n", 1))
    model.latent_accumulate_add_to_last_input = model_args.get(
        "latent_accumulate_add_to_last_input", False
    )
    model.latent_accumulate_add_to_next_input = model_args.get(
        "latent_accumulate_add_to_next_input", False
    )
    model.latent_accumulate_lm_ce_loss = model_args.get(
        "latent_accumulate_lm_ce_loss", False
    )
    if model.latent_accumulate_add_to_last_input and model.latent_accumulate_add_to_next_input:
        raise ValueError(
            "latent_accumulate_add_to_last_input and "
            "latent_accumulate_add_to_next_input are mutually exclusive"
        )
    if model.latent_accumulate_interleave:
        if model.latent_split_n != 1:
            raise ValueError(
                "latent_accumulate_interleave currently requires latent_split_n=1"
            )
        if (
            model.latent_accumulate_add_to_last_input
            or model.latent_accumulate_add_to_next_input
        ):
            raise ValueError(
                "latent_accumulate_interleave does not support "
                "latent_accumulate_add_to_last_input or "
                "latent_accumulate_add_to_next_input"
            )
    elif model.use_init_latent_embed:
        raise ValueError("use_init_latent_embed requires latent_accumulate_interleave=True")
    if model.latent_distribution == "dirichlet" and model.latent_accumulate and model.latent_split_n > 1:
        raise ValueError(
            "Dirichlet latent prediction does not support latent_accumulate with latent_split_n > 1"
        )
    if model.latent_accumulate or model.latent_accumulate_interleave:
        model.latent_embed_token_id = tokenizer.convert_tokens_to_ids("<|latent_embed|>")
        model.latent_embed_in_vocab = (
            model.latent_accumulate_interleave and model.use_init_latent_embed
        )
    if model.latent_pad_with_ellipsis:
        ellipsis_ids = tokenizer(
            "...",
            padding=False,
            return_token_type_ids=False,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0].tolist()
        assert len(ellipsis_ids) == 1, f"'...' should map to one token, got {ellipsis_ids}"
        model.latent_pad_token_id = ellipsis_ids[0]
    elif hasattr(model, "think_token_id"):
        model.latent_pad_token_id = model.think_token_id
    else:
        model.latent_pad_token_id = model.audio_pad_token_id

    if model_args.get("enable_latent_reasoning", False):
        model.enable_latent_reasoning = True
        model.latent_loss_weight = data_args.get("latent_loss_weight", 1.0)
        model.latent_accumulate_lm_ce_loss_weight = data_args.get(
            "latent_accumulate_lm_ce_loss_weight", 1.0
        )
        model.latent_noise_std = data_args.get("latent_noise_std", 0.0)
        model.latent_pad_loss_weight = data_args.get("latent_pad_loss_weight", 1.0)
        model.ss_schedule = data_args.get("ss_schedule", "none")
        model.ss_k = data_args.get("ss_k", 1.0)
        model.ss_warmup_steps = data_args.get("ss_warmup_steps", 0)
        model.ss_min_gt_prob = data_args.get("ss_min_gt_prob", 0.0)
        model.register_buffer("ss_global_step", torch.tensor(0, dtype=torch.long))

        model.latent_target_norm = model_args.get("latent_target_norm", False)
        model.latent_target_fixed_std = model_args.get("latent_target_fixed_std", False)
        if model.latent_target_norm:
            if model.latent_target_fixed_std:
                latent_embed_std = _compute_fixed_latent_embed_std(model)
            else:
                # Running std of compressed target embeddings (EMA-tracked).
                # Persisted across checkpoints via register_buffer.
                latent_embed_std = torch.tensor(1.0, dtype=torch.float32)
            model.register_buffer(
                "latent_embed_std",
                latent_embed_std,
            )

        # Determine latent head output dimension: hidden_size // n in accumulate mode
        latent_output_size = None
        if model.latent_accumulate and model.latent_split_n > 1:
            latent_output_size = model.config.hidden_size // model.latent_split_n

        if model.latent_distribution == "edl":
            from models.modeling_llama_salmonn_omni import EDLLatentHead
            model.edl_latent_head = EDLLatentHead(model.config.hidden_size, output_size=latent_output_size)
            model.use_edl_loss = True
            model.edl_reg_lambda = data_args.get("edl_reg_lambda", 0.1)
        elif model.latent_distribution == "dirichlet":
            from models.modeling_llama_salmonn_omni import DirichletLatentHead
            model.latent_dirichlet_use_scale = not model.latent_target_interpolate
            model.dirichlet_latent_head = DirichletLatentHead(
                model.config.hidden_size,
                use_scale=model.latent_dirichlet_use_scale,
            )
            model.latent_dirichlet_topk = int(data_args.get("latent_dirichlet_topk", 64))
            model.latent_dirichlet_alpha_eps = float(data_args.get("latent_dirichlet_alpha_eps", 1e-4))
            latent_dirichlet_loss_variant = str(
                data_args.get("latent_dirichlet_loss_variant", "legacy") or "legacy"
            ).lower()
            if latent_dirichlet_loss_variant not in ("legacy", "topk_cover"):
                raise ValueError(
                    "latent_dirichlet_loss_variant must be one of "
                    "('legacy', 'topk_cover')"
                )
            model.latent_dirichlet_loss_variant = latent_dirichlet_loss_variant
            model.latent_dirichlet_embed_loss_weight = float(
                data_args.get("latent_dirichlet_embed_loss_weight", 1.0)
            )
            model.latent_dirichlet_dm_loss_weight = float(
                data_args.get("latent_dirichlet_dm_loss_weight", 0.25)
            )
            model.latent_dirichlet_cover_loss_weight = float(
                data_args.get("latent_dirichlet_cover_loss_weight", 0.25)
            )
            model.latent_dirichlet_scale_loss_weight = float(
                data_args.get("latent_dirichlet_scale_loss_weight", 0.01)
            )
        else:
            from models.modeling_llama_salmonn_omni import LatentHead
            model.latent_head_independent_mlps = model_args.get("latent_head_independent_mlps", False)
            model.latent_head = LatentHead(
                model.config.hidden_size,
                output_size=latent_output_size,
                independent_mlps=model.latent_head_independent_mlps,
            )
            model.latent_entropy_lambda = data_args.get("latent_entropy_lambda", 0.01)

    if model_args.get("add_duplex_head", False):
        from models.modeling_llama_salmonn_omni import DuplexHead
        model.duplex_head = DuplexHead(
            model.config.hidden_size,
            use_transformer=model_args.get("duplex_head_transformer", False),
        )
        model.add_duplex_head = True
        model.duplex_loss_weight = data_args.get("duplex_loss_weight", 1.0)
        model.duplex_detach_hidden = model_args.get("duplex_detach_hidden", False)

    reason_level_loss_weight = float(data_args.get("reason_level_loss_weight", 0.0))
    if model_args.get("add_reason_level_head", False):
        from models.modeling_llama_salmonn_omni import ReasonLevelHead
        model.reason_level_head = ReasonLevelHead(model.config.hidden_size)
        model.add_reason_level_head = True
        model.reason_level_loss_weight = reason_level_loss_weight

    if model_args.get("ckpt_path", None) is not None:
        state_dict = _load_state_dict_from_path(model_args.ckpt_path)
        # If the learnable-embedding size in the checkpoint is smaller than the
        # current model (e.g. previously trained with 2, now using 3), extend
        # the checkpoint tensors by appending the model's randomly-initialised
        # extra rows so that the existing rows load correctly.
        expand_map = {
            "model.base_model.model.embed_tokens.additional_embedding": model.model.embed_tokens.additional_embedding,
            "lm_head.new_linear.weight": model.lm_head.new_linear.weight,
        }
        for key, model_param in expand_map.items():
            if key in state_dict and state_dict[key].shape[0] < model_param.shape[0]:
                n_old = state_dict[key].shape[0]
                extra_rows = model_param[n_old:].detach().cpu().to(state_dict[key].dtype)
                state_dict[key] = torch.cat([state_dict[key], extra_rows], dim=0)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if len(missing_keys) > 0:
            logging.warning("Missing keys when loading ckpt_path (%d keys).", len(missing_keys))
        if len(unexpected_keys) > 0:
            logging.warning("Unexpected keys when loading ckpt_path (%d keys).", len(unexpected_keys))
        if getattr(model, "latent_target_norm", False) and getattr(model, "latent_target_fixed_std", False):
            model.latent_embed_std.copy_(_compute_fixed_latent_embed_std(model))

    return tokenizer, model


def apply_to_sample(f, sample):
    if len(sample) == 0:
        return {}

    def _apply(x):
        if torch.is_tensor(x):
            return f(x)
        elif isinstance(x, dict):
            return {key: _apply(value) for key, value in x.items()}
        elif isinstance(x, list):
            return [_apply(x) for x in x]
        else:
            return x

    return _apply(sample)


def move_to_cuda(sample):
    def _move_to_cuda(tensor):
        return tensor.cuda()

    return apply_to_sample(_move_to_cuda, sample)


def prepare_sample(samples, cuda_enabled=True):
    if cuda_enabled:
        samples = move_to_cuda(samples)

    # TODO fp16 support

    return samples


class Collator:
    def __init__(self, debug):
        self.debug = debug

    def __call__(self, samples):
        input_lens = [s["input_len"] for s in samples]
        max_input_len = max(input_lens)

        if self.debug:
            input_ids = torch.stack([s["input_ids"] for s in samples])
            attention_mask = torch.stack([s["attention_mask"] for s in samples])
            input_type_ids = torch.stack([s["input_type_ids"] for s in samples])
            labels = torch.stack([s["labels"] for s in samples])
            loss_weights = torch.stack([s["loss_weights"] for s in samples])

            env_fbank_feature = torch.cat([s["env_fbank_features"] for s in samples], dim=0)#[:, :8000]
            assist_fbank_feature = torch.cat([s["assist_fbank_features"] for s in samples], dim=0)#[:, :8000]
            env_fbank_feature_len = torch.full((env_fbank_feature.shape[0],), env_fbank_feature.shape[1])
            assist_fbank_feature_len = torch.full((assist_fbank_feature.shape[0],), assist_fbank_feature.shape[1])
        else:
            input_ids = torch.stack([s["input_ids"] for s in samples])[:, :max_input_len]
            attention_mask = torch.stack([s["attention_mask"] for s in samples])[:, :max_input_len]
            input_type_ids = torch.stack([s["input_type_ids"] for s in samples])[:, :max_input_len]
            labels = torch.stack([s["labels"] for s in samples])[:, :max_input_len]
            loss_weights = torch.stack([s["loss_weights"] for s in samples])[:, :max_input_len]

            env_fbank_feature_len = torch.cat([s["env_fbank_feature_lens"] for s in samples], dim=0)
            assist_fbank_feature_len = torch.cat([s["assist_fbank_feature_lens"] for s in samples], dim=0)
            env_fbank_feature = torch.cat([s["env_fbank_features"] for s in samples], dim=0)[:, :env_fbank_feature_len.max()]
            assist_fbank_feature = torch.cat([s["assist_fbank_features"] for s in samples], dim=0)[:, :assist_fbank_feature_len.max()]

        n_speech_tokens = [tok for s in samples for tok in s["n_speech_tokens"]]

        tts_featues = [s["tts_features"] for s in samples]
        sent_lens = [s["sent_lens"] for s in samples]

        result = {"input_ids": input_ids, "attention_mask": attention_mask, "input_type_ids": input_type_ids, "labels": labels, "loss_weights": loss_weights, "env_fbank_feature": env_fbank_feature, "env_fbank_feature_len": env_fbank_feature_len, "assist_fbank_feature": assist_fbank_feature, "assist_fbank_feature_len": assist_fbank_feature_len, "n_speech_tokens": n_speech_tokens, "tts_features": tts_featues, "sent_lens": sent_lens}

        if "latent_reason_ids" in samples[0]:
            result["latent_reason_ids"] = torch.stack([s["latent_reason_ids"] for s in samples])
            result["latent_reason_len"] = torch.tensor([s["latent_reason_len"] for s in samples])
            result["latent_mask"] = torch.stack([s["latent_mask"] for s in samples])[:, :max_input_len]

        if "duplex_labels" in samples[0]:
            result["duplex_labels"] = torch.stack([s["duplex_labels"] for s in samples])[:, :max_input_len]

        if "reason_level_label" in samples[0]:
            result["reason_level_labels"] = torch.tensor([s["reason_level_label"] for s in samples], dtype=torch.long)
            result["reason_level_positions"] = torch.tensor([s["reason_level_position"] for s in samples], dtype=torch.long)

        return result


class IterLoader:
    """
    A wrapper to convert DataLoader as an infinite iterator.

    Modified from:
        https://github.com/open-mmlab/mmcv/blob/master/mmcv/runner/iter_based_runner.py
    """

    def __init__(self, dataloader: DataLoader, use_distributed: bool = False):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)
        self._use_distributed = use_distributed
        self._epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            self._epoch += 1
            if hasattr(self._dataloader.sampler, "set_epoch") and self._use_distributed:
                self._dataloader.sampler.set_epoch(self._epoch)
            time.sleep(2)  # Prevent possible deadlock during epoch transition
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)

        return data

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._dataloader)

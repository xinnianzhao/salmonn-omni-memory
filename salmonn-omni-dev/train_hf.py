
import os
os.environ["WANDB_PROJECT"] = "salmonn_omni"
import sys
# [Yu] check before release
sys.path.append("/mnt/bn/audio-visual-llm-data5/yuwenyi/playground/audio_visual_llm_2/audio_visual_llm/models")
sys.path.append("/mnt/bn/audio-visual-llm-data3/wangsiyin/TTS/CosyVoice/third_party/Matcha-TTS")
import json
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Optional, List
import logging
logging.basicConfig(level=logging.WARNING, force=True)

import torch
import transformers
from transformers import Trainer

from utils import load_model
from datasets import SALMONN_omni_Dataset


class ArgsMixin:
    """Adds .get() to dataclasses so existing utils/datasets code works unchanged."""
    def get(self, key, default=None):
        return getattr(self, key, default)


@dataclass
class ModelArguments(ArgsMixin):
    model_name_or_path: str = field(default="/mnt/bn/audio-visual-llm-data2/yuwenyi/ckpt/Meta-Llama-3-8B-Instruct")
    attn_implementation: str = field(default="flash_attention_2")
    autocast_dtype: str = field(default="bfloat16")
    backbone: str = field(default="llama3")
    backbone_setting: List[str] = field(default_factory=lambda: ["lora", "32", "32", "0.1"])
    speech_encoder_type: str = field(default="transformer_v2")
    speech_encoder_trainable: bool = field(default=False)
    speech_enc_llm_proj_setting: List[str] = field(default_factory=lambda: ["2", "2048"])
    speech_synthesizer_type: str = field(default="none")
    tts_loss_weight: float = field(default=0.5)
    add_assist_stream: bool = field(default=False)
    simple_mode: bool = field(default=False)
    enc_path: Optional[str] = field(default=None)   # path to mamba encoder checkpoint
    ckpt_path: Optional[str] = field(default=None)  # path to full model checkpoint
    add_eor_token: bool = field(default=False)
    add_clause_sep_token: bool = field(default=False)
    add_end_of_speech: bool = field(default=False)
    enable_latent_reasoning: bool = field(default=False)
    use_edl_loss: bool = field(default=False)
    latent_distribution: str = field(default="")
    add_duplex_head: bool = field(default=False)
    duplex_head_transformer: bool = field(default=False)
    duplex_detach_hidden: bool = field(default=False)
    add_reason_level_head: bool = field(default=False)
    latent_target_norm: bool = field(default=False)
    latent_target_fixed_std: bool = field(default=False)
    latent_target_interpolate: bool = field(default=False)
    latent_target_interpolate_actual_count: bool = field(default=False)
    latent_pad_with_ellipsis: bool = field(default=False)
    latent_reason_use_question: bool = field(default=False)
    latent_asr: bool = field(default=False)
    latent_head_independent_mlps: bool = field(default=False)
    latent_head_layer: int = field(default=-1)
    latent_accumulate: bool = field(default=False)
    latent_accumulate_interleave: bool = field(default=False)
    use_init_latent_embed: bool = field(default=False)
    latent_freq: int = field(default=1)
    latent_split_n: int = field(default=1)
    latent_accumulate_add_to_last_input: bool = field(default=False)
    latent_accumulate_add_to_next_input: bool = field(default=False)
    latent_accumulate_lm_ce_loss: bool = field(default=False)


@dataclass
class DataArguments(ArgsMixin):
    dataset_dir: str = field(default="")
    context_independent_barge_in_data: str = field(default="/mnt/bn/audio-visual-llm-data5/datasets/multitask_json/salmonn_omni_dia_conv_all_improved_tts_nbi_speaker2sents_3spk.json")
    backchanneling_data: str = field(default="/mnt/bn/audio-visual-llm-data5/datasets/multitask_json/salmonn_omni_dia_conv_all_improved_tts_bc_v2_speaker2sents.json")
    max_seq_len: int = field(default=4500)
    max_audio_len: int = field(default=125)
    delta: float = field(default=0.08)
    template: str = field(default="default")
    num_audio_embs: int = field(default=1)
    num_text_tokens: int = field(default=1)
    think_loss_weight: float = field(default=0.1)
    shift_loss_weight: float = field(default=1.)
    listen_loss_weight: float = field(default=0.1)
    speak_loss_weight: float = field(default=0.1)
    turn_wise_encode: bool = field(default=False)
    barge_in_ratio: float = field(default=0.4)
    diff_shift: bool = field(default=False)
    rev_noise_ratio: float = field(default=0.)
    random_echo: bool = field(default=False)
    random_echo_v2: bool = field(default=False)
    simple_mode_echo_ratio: float = field(default=1.0)
    use_bc_prompt: bool = field(default=False)
    flexible_conv: bool = field(default=False)
    sim_topic_shift: float = field(default=0.0)
    use_multi_speaker_prompt: bool = field(default=False)
    num_reason_tokens: int = field(default=10)
    same_prompt: bool = field(default=False)
    reason_before_speak: bool = field(default=False)
    latent_explicit_reason: bool = field(default=False)
    reason_question_data: Optional[str] = field(default=None)
    reason_loss_weight: float = field(default=0.)
    latent_loss_weight: float = field(default=1.0)
    latent_accumulate_lm_ce_loss_weight: float = field(default=1.0)
    latent_accumulate_interleave_ce_loss_weight: float = field(default=0.0)
    latent_noise_std: float = field(default=0.0)
    latent_pad_loss_weight: float = field(default=1.0)
    ss_schedule: str = field(default="none", metadata={"help": "Scheduled sampling schedule: none, linear, exponential, inverse_sigmoid"})
    ss_k: float = field(default=1.0, metadata={"help": "Schedule parameter: total decay steps (linear), base (exponential), k (inverse_sigmoid)"})
    ss_warmup_steps: int = field(default=0, metadata={"help": "Steps before scheduled sampling begins"})
    ss_min_gt_prob: float = field(default=0.0, metadata={"help": "Minimum ground-truth probability"})
    latent_entropy_lambda: float = field(default=0.01)
    edl_reg_lambda: float = field(default=0.1)
    latent_dirichlet_topk: int = field(default=64)
    latent_dirichlet_alpha_eps: float = field(default=1e-4)
    latent_dirichlet_embed_loss_weight: float = field(default=1.0)
    latent_dirichlet_dm_loss_weight: float = field(default=0.25)
    latent_dirichlet_loss_variant: str = field(default="legacy")
    latent_dirichlet_cover_loss_weight: float = field(default=0.25)
    latent_dirichlet_scale_loss_weight: float = field(default=0.01)
    duplex_loss_weight: float = field(default=1.0)
    reason_level_loss_weight: float = field(default=0.0)
    disable_clause_qa_reason: bool = field(default=False)
    use_text_question: bool = field(default=False)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    report_to: Optional[str] = field(default="wandb")
    run_name: Optional[str] = field(default="debug")
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    use_fp32: bool = field(default=False)
    debug_local: bool = field(default=False)


def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    data_args.lhotse_fbank = model_args.speech_encoder_type in ("zipformer2", "transformer", "transformer_v2")

    config = {
        "model_args": asdict(model_args),
        "data_args": asdict(data_args),
        "training_args": training_args.to_dict(),
    }
    os.makedirs(training_args.output_dir, exist_ok=True)
    with open(os.path.join(training_args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    tokenizer, model = load_model(model_args, data_args)

    train_dataset = SALMONN_omni_Dataset(model_args, data_args, tokenizer)

    if training_args.debug_local:
        import pdb; pdb.set_trace()
        x = train_dataset[0]

    class Collator:
        def __call__(self, samples):
            max_input_len = max(s["input_len"] for s in samples)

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

            tts_features = [s["tts_features"] for s in samples]
            sent_lens = [s["sent_lens"] for s in samples]

            result = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "input_type_ids": input_type_ids,
                "labels": labels,
                "loss_weights": loss_weights,
                "env_fbank_feature": env_fbank_feature,
                "env_fbank_feature_len": env_fbank_feature_len,
                "assist_fbank_feature": assist_fbank_feature,
                "assist_fbank_feature_len": assist_fbank_feature_len,
                "n_speech_tokens": n_speech_tokens,
                "tts_features": tts_features,
                "sent_lens": sent_lens,
            }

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

    class CustomTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.latent_loss_accumulator = 0.0
            self.latent_loss_steps = 0
            self.latent_lm_ce_loss_accumulator = 0.0
            self.latent_lm_ce_loss_steps = 0
            self.duplex_loss_accumulator = 0.0
            self.duplex_loss_steps = 0
            self.reason_level_loss_accumulator = 0.0
            self.reason_level_loss_steps = 0

        # def create_optimizer(self):
        #     if self.optimizer is not None:
        #         return self.optimizer

        #     opt_model = self.model_wrapped if self.is_model_parallel else self.model

        #     no_decay_names = set()
        #     for module_name, module in opt_model.named_modules():
        #         module_cls_name = module.__class__.__name__.lower()
        #         is_norm = "norm" in module_cls_name
        #         if is_norm:
        #             for param_name, _ in module.named_parameters(recurse=False):
        #                 full_name = (
        #                     f"{module_name}.{param_name}"
        #                     if module_name
        #                     else param_name
        #                 )
        #                 no_decay_names.add(full_name)

        #     decay_params = []
        #     no_decay_params = []
        #     for name, param in opt_model.named_parameters():
        #         if not param.requires_grad:
        #             continue
        #         if (
        #             "dirichlet_latent_head" in name
        #             or name.endswith(".bias")
        #             or name in no_decay_names
        #             or "norm" in name.lower()
        #         ):
        #             # Keep the DDP dummy graph for the Dirichlet head, but
        #             # avoid AdamW drifting it via decoupled weight decay on
        #             # all-no-latent batches.
        #             no_decay_params.append(param)
        #         else:
        #             decay_params.append(param)

        #     optimizer_grouped_parameters = []
        #     if decay_params:
        #         optimizer_grouped_parameters.append(
        #             {
        #                 "params": decay_params,
        #                 "weight_decay": self.args.weight_decay,
        #             }
        #         )
        #     if no_decay_params:
        #         optimizer_grouped_parameters.append(
        #             {
        #                 "params": no_decay_params,
        #                 "weight_decay": 0.0,
        #             }
        #         )

        #     try:
        #         optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
        #             self.args, opt_model
        #         )
        #     except TypeError:
        #         optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
        #             self.args
        #         )
        #     self.optimizer = optimizer_cls(
        #         optimizer_grouped_parameters, **optimizer_kwargs
        #     )
        #     return self.optimizer

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            outputs = model(**inputs)

            latent_loss = None
            if isinstance(outputs, dict) and "latent_loss" in outputs:
                latent_loss = outputs["latent_loss"]
            elif hasattr(outputs, "latent_loss"):
                latent_loss = outputs.latent_loss

            if latent_loss is not None:
                loss_val = latent_loss.item() if isinstance(latent_loss, torch.Tensor) else latent_loss
                self.latent_loss_accumulator += loss_val
                self.latent_loss_steps += 1

            latent_lm_ce_loss = None
            if isinstance(outputs, dict) and "latent_lm_ce_loss" in outputs:
                latent_lm_ce_loss = outputs["latent_lm_ce_loss"]
            elif hasattr(outputs, "latent_lm_ce_loss"):
                latent_lm_ce_loss = outputs.latent_lm_ce_loss

            if latent_lm_ce_loss is not None:
                loss_val = latent_lm_ce_loss.item() if isinstance(latent_lm_ce_loss, torch.Tensor) else latent_lm_ce_loss
                self.latent_lm_ce_loss_accumulator += loss_val
                self.latent_lm_ce_loss_steps += 1

            duplex_loss = None
            if isinstance(outputs, dict) and "duplex_loss" in outputs:
                duplex_loss = outputs["duplex_loss"]
            elif hasattr(outputs, "duplex_loss"):
                duplex_loss = outputs.duplex_loss

            if duplex_loss is not None:
                loss_val = duplex_loss.item() if isinstance(duplex_loss, torch.Tensor) else duplex_loss
                self.duplex_loss_accumulator += loss_val
                self.duplex_loss_steps += 1

            reason_level_loss = None
            if isinstance(outputs, dict) and "reason_level_loss" in outputs:
                reason_level_loss = outputs["reason_level_loss"]
            elif hasattr(outputs, "reason_level_loss"):
                reason_level_loss = outputs.reason_level_loss

            if reason_level_loss is not None:
                loss_val = reason_level_loss.item() if isinstance(reason_level_loss, torch.Tensor) else reason_level_loss
                self.reason_level_loss_accumulator += loss_val
                self.reason_level_loss_steps += 1

            loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
            return (loss, outputs) if return_outputs else loss

        def log(self, logs: dict[str, float], *args, **kwargs) -> None:
            if self.latent_loss_steps > 0:
                logs["latent_loss"] = self.latent_loss_accumulator / self.latent_loss_steps
                self.latent_loss_accumulator = 0.0
                self.latent_loss_steps = 0
            if self.latent_lm_ce_loss_steps > 0:
                logs["latent_lm_ce_loss"] = self.latent_lm_ce_loss_accumulator / self.latent_lm_ce_loss_steps
                self.latent_lm_ce_loss_accumulator = 0.0
                self.latent_lm_ce_loss_steps = 0
            if self.duplex_loss_steps > 0:
                logs["duplex_loss"] = self.duplex_loss_accumulator / self.duplex_loss_steps
                self.duplex_loss_accumulator = 0.0
                self.duplex_loss_steps = 0
            if self.reason_level_loss_steps > 0:
                logs["reason_level_loss"] = self.reason_level_loss_accumulator / self.reason_level_loss_steps
                self.reason_level_loss_accumulator = 0.0
                self.reason_level_loss_steps = 0
            super().log(logs, *args, **kwargs)

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=Collator(),
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()

"""Training entrypoint that composes upstream components with TTT memory."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from ..config import ExperimentConfig, config_to_dict
from ..data.serialization import TimelineTokenKind
from ..integration.lora import configure_training_parameters, install_memory_lora
from ..integration.model import SalmonnOmniTTTAdapter
from ..integration.upstream import (
    build_upstream_components,
    fingerprint_source_tree,
)
from ..memory.types import UpdateMode
from ..tracking import configure_wandb_environment, initialize_wandb_run
from .checkpoint import load_memory_checkpoint, save_memory_checkpoint
from .recall_eval import (
    RecallEvaluator,
    answer_nll_per_sample,
)
from .sampler import TimelineReplayGroupedSampler
from .numerics import install_finite_gradient_checks, require_finite_loss
from .resume import ResumableCheckpointMixin, validate_resume_checkpoint, verify_checkpoint_runtime
from .optimizer import parameter_groups
from ..integration.speech_adapter import is_speech_adapter_parameter


def _load_transformers_trainer(config: ExperimentConfig) -> Any:
    """Import Trainer without letting upstream datasets.py shadow HF datasets."""

    upstream_dir = Path(config.upstream.source_dir).expanduser().resolve()
    original_path = list(sys.path)
    sys.path[:] = [
        entry
        for entry in sys.path
        if Path(entry or ".").expanduser().resolve() != upstream_dir
    ]
    try:
        from transformers import Trainer
    except ImportError as exc:
        raise RuntimeError("Transformers is required for training") from exc
    finally:
        sys.path[:] = original_path
    datasets_module = sys.modules.get("datasets")
    datasets_path = getattr(datasets_module, "__file__", None)
    if datasets_path is not None and Path(datasets_path).resolve() == (
        upstream_dir / "datasets.py"
    ):
        raise RuntimeError(
            "transformers.Trainer imported the upstream datasets.py instead of "
            "the Hugging Face datasets package"
        )
    return Trainer


def _training_arguments(config: ExperimentConfig) -> Any:
    try:
        from transformers import TrainingArguments
    except ImportError as exc:
        raise RuntimeError("Transformers is required for training") from exc

    deepspeed = config.training.deepspeed
    if deepspeed:
        deepspeed = str(Path(deepspeed).expanduser().resolve())
    return TrainingArguments(
        output_dir=config.training.output_dir,
        per_device_train_batch_size=config.training.per_device_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.outer_learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        lr_scheduler_type=config.training.lr_scheduler_type,
        adam_beta1=config.training.adam_beta1,
        adam_beta2=config.training.adam_beta2,
        adam_epsilon=config.training.adam_epsilon,
        num_train_epochs=config.training.epochs,
        max_steps=config.training.max_steps,
        max_grad_norm=config.training.gradient_clip_norm,
        bf16=config.training.bf16,
        tf32=True,
        gradient_checkpointing=True,
        dataloader_num_workers=config.training.dataloader_workers,
        remove_unused_columns=False,
        report_to=(
            "wandb"
            if config.wandb.enabled and config.wandb.mode != "disabled"
            else "none"
        ),
        run_name=config.name,
        logging_steps=config.training.logging_steps,
        # Nonfinite training must raise, not be printed as an artificial zero.
        logging_nan_inf_filter=False,
        save_steps=config.training.save_steps,
        save_strategy=config.training.save_strategy,
        save_only_model=config.training.save_only_model,
        do_eval=config.evaluation.enabled,
        eval_strategy=(
            config.evaluation.strategy if config.evaluation.enabled else "no"
        ),
        eval_steps=config.evaluation.steps,
        eval_on_start=(
            config.evaluation.enabled and config.evaluation.run_at_start
        ),
        per_device_eval_batch_size=1,
        deepspeed=deepspeed,
        seed=config.training.seed,
    )


def _write_run_manifest(
    config: ExperimentConfig,
    source_fingerprint: str,
    trainable_names: list,
) -> None:
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "config": config_to_dict(config),
        "upstream_source_fingerprint": source_fingerprint,
        "trainable_parameter_names": trainable_names,
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)


def _write_training_completion(config: ExperimentConfig, trainer: Any) -> None:
    """Record actual distributed completion, not requested Slurm resources.

    Pipeline gates consume this only after training, checkpoint saving and the
    upstream source-integrity check have succeeded. Rank zero is the sole writer.
    """

    if not trainer.is_world_process_zero():
        return
    root = Path(config.training.output_dir)
    payload = {
        "completed": True,
        "world_size": int(trainer.accelerator.num_processes),
        "global_step": int(trainer.state.global_step),
        "epoch": float(trainer.state.epoch),
        "train_samples": len(trainer.train_dataset),
        "eval_samples": (
            len(trainer.eval_dataset) if trainer.eval_dataset is not None else 0
        ),
        "upstream_source_unchanged": True,
        "numerics_guard": "loss_and_pre_optimizer_gradients_v1",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    temporary = root / "training_completion.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    temporary.replace(root / "training_completion.json")


def run_training(config: ExperimentConfig) -> None:
    if not config.training.save_only_model:
        verify_checkpoint_runtime(deepspeed=bool(config.training.deepspeed))
    if config.training.resume_from_checkpoint:
        # Fail before loading the large base if an old weights-only export is
        # accidentally requested as an optimizer/RNG continuation.
        validate_resume_checkpoint(config.training.resume_from_checkpoint)
    configure_wandb_environment(config)
    Trainer = _load_transformers_trainer(config)

    components = build_upstream_components(config)
    base_model = install_memory_lora(components.model, config)
    model = SalmonnOmniTTTAdapter(base_model, config)
    if config.data.timeline_input == 'streaming':
        model.stream_tokenizer = components.tokenizer
    if config.training.initial_memory_checkpoint:
        load_memory_checkpoint(
            model,
            str(
                Path(config.training.initial_memory_checkpoint)
                .expanduser()
                .resolve()
            ),
        )
    trainable_names = configure_training_parameters(model)
    finite_gradient_hooks = install_finite_gradient_checks(model)
    adapter_gradient_observations = {}
    adapter_gradient_peaks = {}
    if config.training.train_speech_adapter:
        # Hooks observe gradients BEFORE ZeRO clears/partitions .grad. A smoke
        # must demonstrate real QA gradients through history, not just a loss.
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and is_speech_adapter_parameter(name):
                def capture_adapter_gradient(gradient, key=name):
                    norm = float(gradient.detach().float().norm().item())
                    adapter_gradient_observations[key] = norm
                    adapter_gradient_peaks[key] = max(norm, adapter_gradient_peaks.get(key, 0.0))
                    return gradient
                finite_gradient_hooks.append(parameter.register_hook(capture_adapter_gradient))
    initial_alpha_offsets = {
        name: parameter.detach().float().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and (
            name.endswith("rms_residual_audio_logit_offset")
            or name.endswith("rms_residual_text_logit_offset")
        )
    }
    alpha_gradient_observations: Dict[str, float] = {}
    alpha_gradient_hooks = []
    for name, parameter in model.named_parameters():
        if name not in initial_alpha_offsets:
            continue

        def capture_alpha_gradient(
            gradient: torch.Tensor,
            parameter_name: str = name,
        ) -> torch.Tensor:
            alpha_gradient_observations[parameter_name] = float(
                gradient.detach().float().norm().item()
            )
            return gradient

        alpha_gradient_hooks.append(parameter.register_hook(capture_alpha_gradient))
    recall_evaluator = None
    if config.evaluation.enabled:
        if components.eval_dataset is None:
            raise RuntimeError("Recall evaluation dataset was not constructed")
        recall_evaluator = RecallEvaluator(
            config,
            components.eval_dataset,
            components.data_collator,
            components.tokenizer,
        )
    _write_run_manifest(config, components.source_fingerprint, trainable_names)
    global_rank = int(os.environ.get("RANK", "0"))
    wandb_run = None
    if global_rank == 0:
        wandb_run = initialize_wandb_run(
            config,
            job_type=config.training.mode,
            run_name=config.name,
            extra_config={
                "trainable_parameter_count": int(
                    sum(
                        parameter.numel()
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                ),
                "upstream_source_fingerprint": components.source_fingerprint,
            },
        )

    class MemoryTrainer(ResumableCheckpointMixin, Trainer):
        _last_gradient_metrics: Dict[str, float] = {}
        _last_gain_metrics: Dict[str, float] = {}

        @staticmethod
        def _output_tensor(output: Any, name: str) -> torch.Tensor:
            """Read one tensor from a ModelOutput or mapping."""

            value = getattr(output, name, None)
            if value is None and isinstance(output, dict):
                value = output.get(name)
            if not torch.is_tensor(value):
                raise TypeError(f"Model output is missing tensor field {name!r}")
            return value

        @staticmethod
        def _active_memory_managers(
            adapter: SalmonnOmniTTTAdapter,
        ) -> list[Any]:
            """Return every TTT manager participating in the configured setup."""

            managers = [
                leaf
                for name in (
                    "memory_manager",
                    "audio_memory_manager",
                    "text_memory_manager",
                )
                if (manager := getattr(adapter, name, None)) is not None
                for leaf in getattr(manager, "writer_managers", (manager,))
            ]
            if not managers:
                raise RuntimeError("Adaptive gain training requires a TTT manager")
            return managers

        def compute_loss(
            self,
            model_arg: torch.nn.Module,
            inputs: Dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            """Add adaptive gain to the collator's answer-only objective."""

            del num_items_in_batch
            gain_weight = float(config.training.adaptive_gain_weight)
            if gain_weight <= 0.0:
                result = super().compute_loss(
                    model_arg,
                    inputs,
                    return_outputs=return_outputs,
                )
                require_finite_loss(result[0] if return_outputs else result)
                return result

            model_inputs = dict(inputs)
            labels = model_inputs.get("labels")
            if not torch.is_tensor(labels) or labels.ndim != 2:
                raise ValueError("Adaptive gain training requires [B,L] labels")
            raw_answer_mask = labels.ne(-100)
            if torch.any(raw_answer_mask.sum(dim=1) == 0):
                raise ValueError("Every QA row requires supervised answer tokens")
            model_inputs["use_cache"] = False
            model_inputs["return_dict"] = True

            adapter = self.accelerator.unwrap_model(model_arg)
            if not isinstance(adapter, SalmonnOmniTTTAdapter):
                raise TypeError("Could not unwrap SalmonnOmniTTTAdapter")
            managers = self._active_memory_managers(adapter)
            previous_mode = adapter.update_mode
            previous_eta = [float(manager.ttt.eta_base) for manager in managers]
            cpu_rng_state = torch.random.get_rng_state()
            cuda_rng_state = (
                torch.cuda.get_rng_state(labels.device)
                if labels.device.type == "cuda"
                else None
            )

            try:
                adapter.set_update_mode(UpdateMode.DETACHED)
                for manager in managers:
                    manager.ttt.eta_base = 0.0
                with torch.no_grad():
                    static_output = adapter(**model_inputs)
                    static_logits = self._output_tensor(static_output, "logits")
                    static_labels = adapter.pack_field_from_last_forward(
                        labels,
                        prefix_value=-100,
                        padding_value=-100,
                    )
                    static_answer_mask = adapter.pack_field_from_last_forward(
                        raw_answer_mask,
                        prefix_value=False,
                        padding_value=False,
                    )
                    static_answer_nll = answer_nll_per_sample(
                        static_logits,
                        static_labels,
                        static_answer_mask,
                    ).detach()
                del static_output, static_logits, static_labels, static_answer_mask
            finally:
                adapter.set_update_mode(previous_mode)
                for manager, eta in zip(managers, previous_eta):
                    manager.ttt.eta_base = eta
                torch.random.set_rng_state(cpu_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state(cuda_rng_state, labels.device)

            adaptive_output = model_arg(**model_inputs)
            adaptive_logits = self._output_tensor(adaptive_output, "logits")
            adaptive_task_loss = self._output_tensor(adaptive_output, "loss")
            adaptive_labels = adapter.pack_field_from_last_forward(
                labels,
                prefix_value=-100,
                padding_value=-100,
            )
            adaptive_answer_mask = adapter.pack_field_from_last_forward(
                raw_answer_mask,
                prefix_value=False,
                padding_value=False,
            )
            adaptive_answer_nll = answer_nll_per_sample(
                adaptive_logits,
                adaptive_labels,
                adaptive_answer_mask,
            )
            margin = float(config.training.adaptive_gain_margin)
            gain_per_sample = F.relu(
                margin + adaptive_answer_nll - static_answer_nll
            )
            gain_loss = gain_per_sample.mean()
            total_loss = adaptive_task_loss + gain_weight * gain_loss
            require_finite_loss(total_loss)
            delta = adaptive_answer_nll.detach() - static_answer_nll
            self._last_gain_metrics = {
                "gain/adaptive_answer_nll": float(
                    adaptive_answer_nll.detach().mean().item()
                ),
                "gain/static_answer_nll": float(static_answer_nll.mean().item()),
                "gain/adaptive_minus_static_nll": float(delta.mean().item()),
                "gain/hinge_loss": float(gain_loss.detach().item()),
                "gain/margin": margin,
                "gain/margin_satisfied_rate": float(
                    (delta <= -margin).float().mean().item()
                ),
                "gain/active_rate": float((gain_per_sample > 0).float().mean().item()),
            }
            if return_outputs:
                return total_loss, adaptive_output
            return total_loss

        def get_decay_parameter_names(self, model_arg: torch.nn.Module) -> list[str]:
            """Exclude scalar RMS alpha logits from optimizer weight decay."""

            names = super().get_decay_parameter_names(model_arg)
            return [
                name
                for name in names
                if not name.endswith("rms_residual_audio_logit_offset")
                and not name.endswith("rms_residual_text_logit_offset")
            ]

        def create_optimizer(self) -> Any:
            """Keep default AdamW, or group opt-in adapter/alpha learning rates."""

            alpha_learning_rate = (
                config.training.rms_residual_alpha_learning_rate
            )
            if alpha_learning_rate is None and not config.training.train_speech_adapter:
                return super().create_optimizer()
            if self.optimizer is not None:
                return self.optimizer

            decay_names = set(self.get_decay_parameter_names(self.model))
            named_parameters = [
                (name, parameter)
                for name, parameter in self.model.named_parameters()
                if parameter.requires_grad
            ]
            alpha_suffixes = (
                "rms_residual_audio_logit_offset",
                "rms_residual_text_logit_offset",
            )
            alpha_parameters = [
                parameter
                for name, parameter in named_parameters
                if name.endswith(alpha_suffixes)
            ]
            if alpha_learning_rate is not None and len(alpha_parameters) != 2:
                raise RuntimeError(
                    "Learnable RMS residual requires exactly two alpha offsets"
                )
            optimizer_groups = parameter_groups(self.model, decay_names, config.training)
            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
                    self.args,
                    self.model,
                )
            if "params" in optimizer_kwargs or "model" in optimizer_kwargs:
                raise RuntimeError(
                    "The configured optimizer cannot accept RMS alpha groups"
                )
            self.optimizer = optimizer_cls(optimizer_groups, **optimizer_kwargs)
            return self.optimizer

        def _get_train_sampler(self) -> Any:
            """Keep recurrent TTT graph depth identical across DDP ranks."""

            if (
                int(self.args.world_size) > 1
                and hasattr(self.train_dataset, "records")
                # A frozen/detached writer has no DDP gradient hooks along the
                # scan. Standard distributed shuffling avoids depth-bucket
                # duplication for reader-only training in BOTH input modes.
                and config.training.parameter_policy != 'reader_only'
            ):
                return TimelineReplayGroupedSampler(
                    self.train_dataset,
                    minibatch_tokens=config.memory.ttt_minibatch_tokens,
                    per_device_batch_size=int(self._train_batch_size),
                    world_size=int(self.args.world_size),
                    seed=int(config.training.seed),
                    gradient_accumulation_steps=int(
                        self.args.gradient_accumulation_steps
                    ),
                    raw_history_tokens=config.data.raw_history_tokens,
                    handoff_history_tokens=(
                        config.data.handoff_history_tokens
                    ),
                    compression_step_tokens=config.memory.compression_step_tokens,
                    commit_policy=config.memory.commit_policy,
                    write_kind_ids=(
                        int(TimelineTokenKind.USER_AUDIO),
                        int(TimelineTokenKind.ASSISTANT_TEXT),
                        int(TimelineTokenKind.TURN_BOUNDARY),
                        *(
                            (int(TimelineTokenKind.DENSE_STATE),)
                            if (
                                config.memory.retain_state_tokens_override
                                if config.memory.retain_state_tokens_override
                                is not None
                                else config.setup.spec.retain_state_tokens
                            )
                            else ()
                        ),
                    ),
                )
            return super()._get_train_sampler()

        @staticmethod
        def _group_gradient_norm(
            named_parameters: list,
            predicate: Any,
        ) -> float:
            squared_norm = 0.0
            for name, parameter in named_parameters:
                if predicate(name) and parameter.grad is not None:
                    squared_norm += float(
                        parameter.grad.detach().float().pow(2).sum().item()
                    )
            return squared_norm**0.5

        def training_step(
            self,
            model_arg: torch.nn.Module,
            inputs: Dict[str, Any],
            *args: Any,
            **kwargs: Any,
        ) -> torch.Tensor:
            alpha_gradient_observations.clear()
            adapter_gradient_observations.clear()
            loss = super().training_step(model_arg, inputs, *args, **kwargs)
            logging_steps = max(int(self.args.logging_steps), 1)
            if (self.state.global_step + 1) % logging_steps == 0:
                named_parameters = list(model_arg.named_parameters())
                if config.training.deepspeed:
                    # ZeRO-2 may clear or partition ``parameter.grad`` before this
                    # callback.  Do not emit false zero norms from that view.
                    self._last_gradient_metrics = {
                        "grad/deepspeed_parameter_view_partitioned": 1.0,
                    }
                else:
                    self._last_gradient_metrics = {
                        "grad/ttt": self._group_gradient_norm(
                            named_parameters,
                            lambda name: "memory_manager." in name,
                        ),
                        "grad/memory_lora": self._group_gradient_norm(
                            named_parameters,
                            lambda name: "lora_" in name and ".memory." in name,
                        ),
                        "grad/delimiters": self._group_gradient_norm(
                            named_parameters,
                            lambda name: "prefix_packer." in name,
                        ),
                        "grad/frozen_tensors": float(
                            sum(
                                parameter.grad is not None
                                for _, parameter in named_parameters
                                if not parameter.requires_grad
                            )
                        ),
                        "grad/nonfinite_tensors": float(
                            sum(
                                not torch.isfinite(parameter.grad).all().item()
                                for _, parameter in named_parameters
                                if parameter.grad is not None
                            )
                        ),
                    }
                if initial_alpha_offsets:
                    audio_gradient = max(
                        (
                            value
                            for name, value in alpha_gradient_observations.items()
                            if name.endswith("rms_residual_audio_logit_offset")
                        ),
                        default=0.0,
                    )
                    text_gradient = max(
                        (
                            value
                            for name, value in alpha_gradient_observations.items()
                            if name.endswith("rms_residual_text_logit_offset")
                        ),
                        default=0.0,
                    )
                    self._last_gradient_metrics.update(
                        {
                            "grad/rms_residual_alpha_audio": audio_gradient,
                            "grad/rms_residual_alpha_text": text_gradient,
                            "grad/rms_residual_alpha": (
                                audio_gradient**2 + text_gradient**2
                            )
                            ** 0.5,
                        }
                    )
                if config.training.train_speech_adapter:
                    self._last_gradient_metrics['grad/speech_adapter'] = sum(
                        value**2 for value in adapter_gradient_observations.values())**0.5
                    self._last_gradient_metrics['grad/speech_adapter_tensors'] = float(
                        len(adapter_gradient_observations))
            return loss

        def log(self, logs: Dict[str, float], *args: Any, **kwargs: Any) -> None:
            is_evaluation = any(
                name.startswith("eval_") or name.startswith("final_eval_")
                for name in logs
            )
            if not is_evaluation:
                for name, value in model.last_memory_metrics.items():
                    if torch.is_tensor(value):
                        logs["train_ttt/%s" % name] = float(
                            value.detach().float().item()
                        )
                logs.update(self._last_gain_metrics)
            logs.update(self._last_gradient_metrics)
            super().log(logs, *args, **kwargs)

        def evaluate(
            self,
            eval_dataset: Any = None,
            ignore_keys: Any = None,
            metric_key_prefix: str = "eval",
        ) -> Dict[str, float]:
            del eval_dataset, ignore_keys
            if recall_evaluator is None:
                return super().evaluate(metric_key_prefix=metric_key_prefix)
            adapter = self.accelerator.unwrap_model(self.model)
            if not isinstance(adapter, SalmonnOmniTTTAdapter):
                raise TypeError(
                    "The recall evaluator could not recover SalmonnOmniTTTAdapter"
                )
            metrics = recall_evaluator.evaluate(
                adapter,
                global_step=int(self.state.global_step),
                metric_key_prefix=metric_key_prefix,
                process_index=int(self.accelerator.process_index),
                world_size=int(self.accelerator.num_processes),
            )
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(
                self.args,
                self.state,
                self.control,
                metrics,
            )
            return metrics

    try:
        trainer = MemoryTrainer(
            checkpoint_config=config,
            model=model,
            args=_training_arguments(config),
            train_dataset=components.train_dataset,
            eval_dataset=(
                components.eval_dataset if config.evaluation.enabled else None
            ),
            data_collator=components.data_collator,
        )
        trainer.train(resume_from_checkpoint=config.training.resume_from_checkpoint)
        final_eval_metrics = None
        if config.evaluation.enabled and config.evaluation.run_at_end:
            final_eval_metrics = trainer.evaluate(
                metric_key_prefix="final_eval",
            )
        alpha_training_summary = None
        if initial_alpha_offsets:
            current_parameters = dict(model.named_parameters())
            alpha_training_summary = {
                "learning_rate": float(
                    config.training.rms_residual_alpha_learning_rate
                ),
                "parameters": {},
            }
            unchanged = []
            for name, initial_value in initial_alpha_offsets.items():
                current_value = current_parameters[name].detach().float().cpu()
                delta = float((current_value - initial_value).item())
                alpha_training_summary["parameters"][name] = {
                    "initial_offset": float(initial_value.item()),
                    "final_offset": float(current_value.item()),
                    "offset_delta": delta,
                }
                if delta == 0.0:
                    unchanged.append(name)
            alpha_summary_path = (
                Path(config.training.output_dir) / "alpha_training_summary.json"
            )
            with alpha_summary_path.open("w", encoding="utf-8") as stream:
                json.dump(alpha_training_summary, stream, indent=2)
            if unchanged:
                raise RuntimeError(
                    "Learnable RMS alpha offsets did not update: %s"
                    % ", ".join(unchanged)
                )
        memory_checkpoint = Path(config.training.output_dir) / "memory_state.pt"
        # Distributed pipeline: never let eight ranks concurrently overwrite the
        # same final checkpoint. ZeRO-2 retains replicated model parameters.
        trainer.accelerator.wait_for_everyone()
        if trainer.is_world_process_zero():
            save_memory_checkpoint(model, str(memory_checkpoint))
            if config.training.train_speech_adapter:
                if not adapter_gradient_peaks or not any(adapter_gradient_peaks.values()):
                    raise RuntimeError('No nonzero QA gradients reached the speech adapter')
                audit = dict(encoder_frozen=not any(p.requires_grad for p in model.base_model.speech_encoder.parameters()),
                             adapter_learning_rate=config.training.speech_adapter_learning_rate,
                             parameter_peak_gradient_norms=adapter_gradient_peaks,
                             global_step=trainer.state.global_step)
                (Path(config.training.output_dir)/'speech_adapter_training_audit.json').write_text(
                    json.dumps(audit, indent=2)+'\n')
        trainer.accelerator.wait_for_everyone()

        final_fingerprint = fingerprint_source_tree(config.upstream.source_dir)
        if final_fingerprint != components.source_fingerprint:
            raise RuntimeError("The upstream source tree changed during training")
        trainer.accelerator.wait_for_everyone()
        _write_training_completion(config, trainer)
        trainer.accelerator.wait_for_everyone()
        if wandb_run is not None:
            wandb_run.summary["upstream_source_unchanged"] = True
            wandb_run.summary["memory_checkpoint"] = str(memory_checkpoint.resolve())
            if final_eval_metrics is not None:
                for name, value in final_eval_metrics.items():
                    wandb_run.summary[name] = value
            if alpha_training_summary is not None:
                for name, values in alpha_training_summary["parameters"].items():
                    modality = "audio" if "audio" in name else "text"
                    wandb_run.summary[
                        f"rms_residual_{modality}_offset_delta"
                    ] = values["offset_delta"]
    finally:
        for handle in finite_gradient_hooks:
            handle.remove()
        if wandb_run is not None:
            wandb_run.finish()

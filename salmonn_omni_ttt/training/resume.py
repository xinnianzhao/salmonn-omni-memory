"""Compact model exports plus complete, validated Trainer/ZeRO resume state.

Use Hugging Face's checkpoint lifecycle for optimizer/scheduler/scaler/RNG and
Trainer state. Only the DeepSpeed save branch differs: exclude frozen model
parameters, as HF does for direct PEFT models. Our outer TTT adapter is not a
PeftModel, so HF cannot detect that exclusion automatically.
"""
from __future__ import annotations

import hashlib
import codecs
import importlib.util
import inspect
import json
from pathlib import Path

import torch

from ..config import config_to_dict
from .checkpoint import load_memory_checkpoint, save_memory_checkpoint

RESUME_MARKER = 'resume_state.json'


def verify_checkpoint_runtime(*, deepspeed=False):
    """Catch pruned runtime assets before a long run reaches its first save."""
    codecs.lookup('latin1')  # NumPy RNG serialization needs this stdlib codec.
    if deepspeed:
        spec = importlib.util.find_spec('deepspeed')
        source = Path(spec.origin).parent/'utils/zero_to_fp32.py' if spec and spec.origin else None
        if source is None or not source.is_file():
            raise RuntimeError('DeepSpeed checkpoint recovery source zero_to_fp32.py is missing; '
                               'restore the installed-version package source before training')


def checkpoint_contract(config, args):
    """Changing the dataset/allocator/schedule is a warm start, not exact resume."""
    from .sampler import allocator_source_fingerprint
    value = config_to_dict(config)
    training = dict(value['training'])
    for key in ('output_dir', 'resume_from_checkpoint', 'initial_memory_checkpoint',
                'logging_steps', 'save_strategy', 'save_steps', 'save_only_model'):
        training.pop(key, None)
    files = {}
    paths = [value['data'].get(key) for key in ('dataset_dir', 'timeline_manifest', 'stream_manifest')]
    paths.extend((value['upstream'].get('architecture_config'), value['training'].get('deepspeed')))
    base = Path(value['upstream']['checkpoint'])
    paths.extend(str(base/name) for name in ('config.json', 'model.safetensors.index.json'))
    for path in paths:
        if path and Path(path).is_file():
            digest = hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
            files[str(Path(path).resolve())] = digest.hexdigest()
    # Actual Trainer arguments also cover small diagnostic runs which override
    # config max_steps/batching; both sides must retain the original schedule.
    actual = {key: getattr(args, key) for key in (
        'max_steps', 'num_train_epochs', 'per_device_train_batch_size',
        'gradient_accumulation_steps', 'learning_rate', 'lr_scheduler_type',
        'warmup_ratio', 'weight_decay', 'seed', 'data_seed', 'bf16')}
    actual = {key: getattr(item, 'value', item) for key,item in actual.items()}
    contract = dict(model={key:value[key] for key in ('upstream','setup','memory','model','data','runtime')},
                    training=training, trainer=actual, input_sha256=files,
                    allocator_source_sha256=allocator_source_fingerprint())
    # Dataclass tuple fields become lists in the persisted JSON. Compare the
    # same canonical representation after restart, not Python container types.
    return json.loads(json.dumps(contract))


def validate_resume_checkpoint(path):
    """No silent optimizer reset when an old/partial model-only path is passed."""
    root = Path(path)
    marker = root/RESUME_MARKER
    if not marker.is_file():
        raise ValueError(f'{root} has no complete optimizer/RNG resume state; '
                         'use initial_memory_checkpoint for an intentional weights-only warm start')
    return _validate_resume_payload(root, json.loads(marker.read_text()))


def _validate_resume_payload(root, saved):
    if saved.get('schema') != 'ttt_training_resume_v1' or saved.get('complete') is not True:
        raise ValueError('Incomplete training checkpoint: ' + str(root))
    if saved.get('backend') not in ('trainer', 'deepspeed') or int(saved.get('world_size', 0)) < 1:
        raise ValueError('Invalid training checkpoint backend/world size')
    for relative, size in saved.get('files', {}).items():
        target = root/relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts:
            raise ValueError('Invalid checkpoint inventory path')
        if not target.is_file() or target.stat().st_size != size or size <= 0:
            raise ValueError('Missing/truncated training state: ' + str(target))
    required = {'memory_state.pt', 'trainer_state.json'}
    ranks = int(saved['world_size'])
    required.update({'rng_state.pth'} if ranks == 1 else {f'rng_state_{i}.pth' for i in range(ranks)})
    if saved['backend'] == 'deepspeed':
        required.add('latest')
        names = set(saved['files'])
        if (sum(name.endswith('_optim_states.pt') for name in names) < ranks
                or not any(name.endswith('_model_states.pt') for name in names)):
            raise ValueError('Incomplete DeepSpeed optimizer/model shards')
    else:
        required.update(('optimizer.pt','scheduler.pt'))
    if not required.issubset(saved['files']):
        raise ValueError('Missing optimizer/scheduler/RNG checkpoint inventory')
    state = json.loads((root/'trainer_state.json').read_text())
    if state['global_step'] != saved['global_step'] or state['epoch'] != saved['epoch']:
        raise ValueError('Trainer counters do not match saved optimizer checkpoint')
    return saved


def allow_missing_frozen_parameters(model):
    """Preserve strict trainable-key loading for DeepSpeed's compact module state.

    The frozen base was strictly loaded from the SAME source before engine
    construction. Ignore only its omitted frozen parameters, not missing buffers,
    trainable parameters or unexpected keys. Scope this hook to a validated resume.
    """
    frozen = {name for name,p in model.named_parameters() if not p.requires_grad}
    def post_load(module, incompatible):
        incompatible.missing_keys[:] = [name for name in incompatible.missing_keys if name not in frozen]
    return model.register_load_state_dict_post_hook(post_load)


class ResumableCheckpointMixin:
    def __init__(self, *args, checkpoint_config, **kwargs):
        self.checkpoint_config = checkpoint_config
        super().__init__(*args, **kwargs)

    def save_model(self, output_dir=None, _internal_call=False):
        """The inference export remains compact; the parent saves training state."""
        destination = Path(output_dir or self.args.output_dir)
        self.accelerator.wait_for_everyone()
        if self.args.should_save:
            destination.mkdir(parents=True, exist_ok=True)
            save_memory_checkpoint(self.accelerator.unwrap_model(self.model), str(destination/'memory_state.pt'))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        compact = Path(resume_from_checkpoint)/'memory_state.pt'
        if compact.is_file():
            target = self.accelerator.unwrap_model(self.model if model is None else model)
            load_memory_checkpoint(target, str(compact))
            return
        return super()._load_from_checkpoint(resume_from_checkpoint, model=model)

    def _save_optimizer_and_scheduler(self, output_dir):
        if not self.is_deepspeed_enabled:
            return super()._save_optimizer_and_scheduler(output_dir)
        from accelerate.utils import DeepSpeedSchedulerWrapper
        engine = self.model_wrapped
        if 'exclude_frozen_parameters' not in inspect.signature(engine.save_checkpoint).parameters:
            raise RuntimeError('DeepSpeed must support saving without the frozen backbone')
        # ALL ranks must call this: ZeRO-2 optimizer state is partitioned.
        if engine.save_checkpoint(output_dir, exclude_frozen_parameters=True) is False:
            raise OSError('DeepSpeed checkpoint saving failed')
        # This mirrors HF Trainer's external-scheduler branch. A native DS
        # scheduler is already stored by engine.save_checkpoint itself.
        if self.args.should_save and not isinstance(self.lr_scheduler, DeepSpeedSchedulerWrapper):
            torch.save(self.lr_scheduler.state_dict(), Path(output_dir)/'scheduler.pt')

    def _save_checkpoint(self, model, trial):
        output = Path(self._get_output_dir(trial=trial))/f'checkpoint-{self.state.global_step}'
        if self.args.should_save:
            (output/RESUME_MARKER).unlink(missing_ok=True)
        self.accelerator.wait_for_everyone()
        # HF saves model, optimizer/scheduler/scaler, each rank's RNG, Trainer
        # counters and then applies its existing retention policy.
        super()._save_checkpoint(model, trial)
        self.accelerator.wait_for_everyone()
        if not self.args.save_only_model and self.args.should_save:
            files = {str(p.relative_to(output)):p.stat().st_size
                     for p in output.rglob('*')
                     if p.is_file() and p.name not in (RESUME_MARKER, RESUME_MARKER+'.tmp')}
            payload = dict(schema='ttt_training_resume_v1', complete=True,
                backend='deepspeed' if self.is_deepspeed_enabled else 'trainer',
                world_size=int(self.accelerator.num_processes), global_step=int(self.state.global_step),
                epoch=float(self.state.epoch), exclude_frozen_parameters=True,
                contract=checkpoint_contract(self.checkpoint_config, self.args), files=files)
            # Publish the completion marker only after every expected state
            # file/rank exists. A quota error must never create a resumable tag.
            _validate_resume_payload(output, payload)
            temporary = output/(RESUME_MARKER+'.tmp')
            temporary.write_text(json.dumps(payload, indent=2)+'\n')
            temporary.replace(output/RESUME_MARKER)
        self.accelerator.wait_for_everyone()

    def train(self, resume_from_checkpoint=None, *args, **kwargs):
        hook = None
        if resume_from_checkpoint is True:
            from transformers.trainer_utils import get_last_checkpoint
            resume_from_checkpoint = get_last_checkpoint(self.args.output_dir)
            if resume_from_checkpoint is None:
                raise ValueError('No checkpoint exists to resume')
        if resume_from_checkpoint:
            saved = validate_resume_checkpoint(resume_from_checkpoint)
            if (saved['world_size'] != self.accelerator.num_processes
                    or saved['contract'] != checkpoint_contract(self.checkpoint_config, self.args)
                    or (saved['backend']=='deepspeed') != self.is_deepspeed_enabled):
                raise ValueError('Resume requires the same base, dataset, allocator, world size and training schedule; '
                                 'use initial_memory_checkpoint for a changed experiment')
            if self.is_deepspeed_enabled:
                # HF's DS path bypasses _load_from_checkpoint. Preload the full
                # compact export, then let DS restore its optimizer/master weights.
                load_memory_checkpoint(self.model, str(Path(resume_from_checkpoint)/'memory_state.pt'))
                hook = allow_missing_frozen_parameters(self.model)
        try:
            return super().train(resume_from_checkpoint, *args, **kwargs)
        finally:
            if hook is not None:
                hook.remove()

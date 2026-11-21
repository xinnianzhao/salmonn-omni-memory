"""Prepare downstream inference kernels without retaining a dummy conversation.

Warmup belongs to a resident model/process, not to each conversation. Only
ephemeral fast states/KV are written. Training parameters, RNG and any real
runtime session remain unchanged; no encoder/TTS or benchmark data is used.
"""
from __future__ import annotations

from copy import deepcopy
import math
import threading
import time
import weakref

import torch

from ..data.serialization import TimelineEmbeddingBatch, TimelineTokenKind as K
from ..memory.types import MemoryBatch, UpdateMode

_reports = weakref.WeakKeyDictionary()
_lock = threading.RLock()


def prepare_rollout_inference(adapter, tokenizer, *, prefix_mode='ttt', report_path):
    """Startup shared by GigaSpeech/LongMemEval; report cost outside sample timing."""
    import json
    from pathlib import Path
    if prefix_mode not in ('ttt','ttt_no_inner_update'):
        raise ValueError('Unsupported TTT prefix mode')
    writers = getattr(adapter.memory_manager,'writer_managers',(adapter.memory_manager,))
    original = [float(w.ttt.eta_base) for w in writers]
    ids = tokenizer('<|start_header_id|>assistant<|end_header_id|>\n\n',
                    add_special_tokens=False)['input_ids']
    try:
        if prefix_mode == 'ttt_no_inner_update':
            for writer in writers:writer.ttt.eta_base=0.
        report = warmup_inference(adapter,prompt_ids=torch.as_tensor(ids,dtype=torch.long).reshape(1,-1))
    finally:
        for writer,eta in zip(writers,original):writer.ttt.eta_base=eta
    report['memory_prefix_mode']=prefix_mode
    path=Path(report_path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
    print(json.dumps(dict(stage='inference_warmup',wall_seconds=report['wall_seconds'],
                         reused=report['reused'],report=str(path))),flush=True)
    return report


def _cache_length(cache):
    if hasattr(cache, 'get_seq_length'):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def _signature(adapter, device, dtype, prompt):
    manager = adapter.memory_manager
    writers = getattr(manager, 'writer_managers', (manager,))
    base=getattr(adapter,'base_model',None)
    attention=tuple(getattr(getattr(module,'config',None),'_attn_implementation',None)
                    for module in (base,getattr(base,'model',None)))
    return (str(device), str(dtype), tuple(prompt.shape),
            attention,
            repr(adapter.experiment_config.data),
            tuple((type(w.ttt).__name__, repr(w.config), float(w.ttt.eta_base),
                   w.ttt.detached_update_backend) for w in writers))


def warmup_inference(adapter, *, prompt_ids=None, passes=2, force=False):
    """Run the actual allocator/TTT/compression/prefill/decode before readiness.

    Call after loading weights and moving the model to its inference device.
    Covers shared/dual memory and both commit policies. A changed device,
    dtype, eta, update backend, budget or prompt shape requires new warmup.
    Repeated calls on a prepared model are cheap and never reset real history.
    """
    if passes < 1:
        raise ValueError('Warmup requires at least one complete pass')
    if getattr(adapter, 'training', False):
        raise ValueError('Inference warmup requires model.eval(), never training')
    if getattr(adapter, 'memory_manager', None) is None:
        raise ValueError('Inference warmup requires a TTT memory manager')
    parameter = next(adapter.parameters())
    device, dtype = parameter.device, parameter.dtype
    if prompt_ids is None:
        # One dummy token also supports legacy prefix_insert_position=1.
        length = max(1, adapter.experiment_config.data.prefix_insert_position)
        prompt_ids = torch.zeros((1, length), dtype=torch.long, device=device)
    else:
        prompt_ids = prompt_ids.to(device=device, dtype=torch.long)
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
        raise ValueError('Warmup prompt must have shape [1, nonempty length]')
    key = (passes, *_signature(adapter, device, dtype, prompt_ids))
    with _lock:
        cached = _reports.get(adapter, {}).get(key)
        if cached is not None and not force:
            return {**deepcopy(cached), 'reused': True}
        report = _run_warmup(adapter, prompt_ids, passes, device, dtype)
        _reports.setdefault(adapter, {})[key] = deepcopy(report)
        return report


def _run_warmup(adapter, prompt_ids, passes, device, dtype):
    from .evaluation import CausalEvaluationRuntime

    started = time.perf_counter()
    manager = adapter.memory_manager
    config = adapter.experiment_config
    writers = getattr(manager, 'writer_managers', (manager,))
    memory_budget = config.memory.memory_tokens
    group = (config.memory.compression_step_tokens if config.memory.commit_policy == 'fixed_write'
             else config.data.handoff_history_tokens)
    # Both dual pools must fill, even with an asymmetric quota. The synthetic
    # stream allocates half the write positions to each content modality.
    fill = memory_budget
    if len(writers) > 1:
        fill = max(fill, 2*max(w.config.memory_tokens for w in writers))
    fill = max(fill, config.memory.long_span_tokens,
               config.memory.history_replay_tokens if config.memory.history_replay_weight else 0)
    writes = (math.ceil(fill/group)+1)*group
    total = config.data.raw_history_tokens+writes
    hidden = config.model.hidden_size
    minibatch = config.memory.ttt_minibatch_tokens
    saved = {name:getattr(adapter,name) for name in ('last_prefix_plan','last_memory_metrics')
             if hasattr(adapter,name)}
    runtime = None
    stages = []
    coverage = {'full_updates':0, 'compression_commits':0, 'full_memory':False,
                'padding_valid_counts':[], 'single_modalities':[], 'kv_rebuilds':0,
                'decode_calls':0, 'prefill_lengths':[], 'partial_pool_merges':0}

    def sync():
        if device.type == 'cuda':torch.cuda.synchronize(device)

    def timed(name, function):
        sync(); tick = time.perf_counter()
        value = function()
        sync()
        stages.append(dict(name=name, wall_ms=(time.perf_counter()-tick)*1000))
        return value

    def inputs(_snapshot):
        return dict(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), return_dict=True)

    def decode(cache):
        coverage['decode_calls'] += 1
        return adapter.runtime_decode(input_ids=prompt_ids[:,-1:], past_key_values=cache,
            attention_mask=torch.ones((1,_cache_length(cache)+1),device=device,dtype=torch.long),
            return_dict=True)

    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode(), torch.autocast(
                device.type, dtype=dtype if dtype in (torch.float16,torch.bfloat16) else torch.bfloat16,
                enabled=device.type=='cuda' and dtype in (torch.float16,torch.bfloat16)):
            # fork_rng restores the caller's generators, so enabling warmup
            # cannot change sampled answers or the next real input's RNG.
            generator = torch.Generator(device=device).manual_seed(20261028)
            positions = torch.arange(total,device=device).unsqueeze(0)
            segments = positions//max(1,minibatch//2)
            kinds = segments.remainder(2)
            timeline = TimelineEmbeddingBatch(
                embeddings=torch.randn((1,total,hidden),device=device,dtype=dtype,generator=generator)*.02,
                token_kinds=kinds, turn_ids=positions//minibatch,
                segment_ids=segments, order_ids=positions,
                valid_mask=torch.ones((1,total),device=device,dtype=torch.bool))
            initial = min(6,config.data.raw_history_tokens)
            for pass_id in range(passes):
                runtime = CausalEvaluationRuntime(adapter, inputs)
                runtime.append_stream(timeline.slice_tokens(0,initial))
                cache = timed(f'{pass_id}/initial_prefill',runtime.prefill_current)
                timed(f'{pass_id}/initial_decode',lambda:decode(cache))
                timed(f'{pass_id}/stream_updates_and_compression',
                      lambda:runtime.append_stream(timeline.slice_tokens(initial,total)))
                snapshot = runtime.session.snapshot()
                coverage['full_updates'] += snapshot.ttt_updates
                coverage['compression_commits'] += snapshot.compression_commits
                coverage['kv_rebuilds'] += runtime.controller.rebuild_count
                if int(snapshot.memory_mask.sum().item()) != memory_budget:
                    raise RuntimeError('Warmup did not fill every configured memory pool')
                coverage['full_memory'] = True
                timed(f'{pass_id}/full_memory_decode',lambda:decode(runtime.controller.cache))

                # Exercise physical update padding, empty objectives and
                # modality-isolated batches without committing dummy padding.
                state = runtime.session.state
                for case_id,(valid,modality) in enumerate(((minibatch,0),(minibatch,1),(1,0),
                                                         (minibatch-1,1),(0,0),(minibatch,2))):
                    orders = torch.arange(minibatch,device=device).unsqueeze(0)+total+case_id*minibatch
                    block = MemoryBatch(
                        embeddings=torch.randn((1,minibatch,hidden),device=device,dtype=dtype,generator=generator)*.02,
                        valid_mask=torch.arange(minibatch,device=device).unsqueeze(0)<valid,
                        modality_ids=torch.full((1,minibatch),modality,device=device,dtype=torch.long),
                        role_ids=torch.full((1,minibatch),int(modality!=0),device=device,dtype=torch.long),
                        turn_ids=torch.zeros((1,minibatch),device=device,dtype=torch.long),
                        segment_ids=orders,order_ids=orders)
                    result = timed(f'{pass_id}/update_valid_{valid}_modality_{modality}',
                        lambda:manager.update_minibatch(block,state=state,mode=UpdateMode.DETACHED))
                    state = result.state
                    if valid:
                        # Normal fixed commits keep all physical slots, even
                        # if only one real token survives a pressure flush.
                        candidates = result.candidates
                        padding = config.memory.compression_step_tokens-minibatch
                        if padding:
                            values={}
                            for name,value in vars(candidates).items():
                                values[name]=(None if value is None else torch.cat((value,
                                    value.new_zeros((1,padding,*value.shape[2:]))),dim=1))
                            candidates=MemoryBatch(**values)
                        state=timed(f'{pass_id}/partial_pool_merge_{valid}_modality_{modality}',
                            lambda:manager.commit_candidates(candidates,state,allow_padded_group=True))
                        coverage['partial_pool_merges']+=1
                    coverage['padding_valid_counts'].append(valid)
                    coverage['single_modalities'].append(modality)
                del state,result,block,candidates

                # Warm the longest visible [memory | HANDOFF | RAW] prefix,
                # not just the smaller prefix immediately after a commit.
                for handoff in sorted({0, min(minibatch-1,config.data.handoff_history_tokens-1),
                                       config.data.handoff_history_tokens-1}):
                    raw = torch.randn((1,config.data.raw_history_tokens,hidden),device=device,dtype=dtype,generator=generator)*.02
                    pending = torch.randn((1,handoff,hidden),device=device,dtype=dtype,generator=generator)*.02
                    visible,mask = adapter.compose_visible_prefix(snapshot.memory_embeddings,snapshot.memory_mask,
                        pending,torch.ones((1,handoff),device=device,dtype=torch.bool),
                        raw,torch.ones(raw.shape[:2],device=device,dtype=torch.bool))
                    coverage['prefill_lengths'].append(int(mask.sum().item())+prompt_ids.shape[1])
                    output = timed(f'{pass_id}/prefill_handoff_{handoff}',
                        lambda:adapter.runtime_prefill(visible,mask,**inputs(snapshot)))
                    cache = output['past_key_values'] if isinstance(output,dict) else output.past_key_values
                    timed(f'{pass_id}/decode_handoff_{handoff}',lambda:decode(cache))
                    del output,cache,visible,mask,raw,pending
                runtime.reset()
                runtime = None
            sync()
    finally:
        if runtime is not None:runtime.reset()
        for name,value in saved.items():setattr(adapter,name,value)
        # No empty_cache(): allocator caches are part of the prepared process.
    coverage['padding_valid_counts'] = sorted(set(coverage['padding_valid_counts']))
    coverage['single_modalities'] = sorted(set(coverage['single_modalities']))
    coverage['prefill_lengths'] = sorted(set(coverage['prefill_lengths']))
    import os
    return dict(schema='ttt_inference_warmup_v1',reused=False,device=str(device),dtype=str(dtype),
                passes=passes,wall_seconds=time.perf_counter()-started,synthetic_positions=total,
                torch_version=torch.__version__,cuda_module_loading=os.environ.get('CUDA_MODULE_LOADING','default'),
                eta_base=[float(w.ttt.eta_base) for w in writers],memory_tokens=memory_budget,
                commit_policy=config.memory.commit_policy,
                scope='downstream TTT/compression/LLM only; excludes encoder/TTS',
                coverage=coverage,stages=stages,conversation_state_retained=False)

"""DOMAIN-ADAPTATION: answer-only teacher forcing, no gold-answer audio.

The complete history+spoken-query timeline is shared with rollout. Text-only
answers match autoregressive QA decoding; no duplex state/TTS targets are added.
"""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .long_context import assistant_header_ids


class TextAnswerDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.data = json.loads(Path(path).read_text())
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        answer = row['metadata']['target_answer']
        if answer.strip() != row['text'][0]['assistant'].strip():
            raise ValueError('Gold answer mismatch')
        header = assistant_header_ids(self.tokenizer)
        answer_ids = self.tokenizer(answer+'<|eot_id|>', add_special_tokens=False)['input_ids']
        return {'input_ids': torch.tensor(header+answer_ids, dtype=torch.long),
                'labels': torch.tensor([-100]*len(header)+answer_ids, dtype=torch.long)}


class TextTimelineCollator:
    def __call__(self, samples):
        width = max(s['input_ids'].numel() for s in samples)
        result = {'input_ids': torch.zeros(len(samples), width, dtype=torch.long),
                  'attention_mask': torch.zeros(len(samples), width, dtype=torch.long),
                  'labels': torch.full((len(samples), width), -100, dtype=torch.long),
                  'use_cache': False}
        for i,s in enumerate(samples):
            n = s['input_ids'].numel()
            result['input_ids'][i,:n] = s['input_ids']
            result['attention_mask'][i,:n] = 1
            result['labels'][i,:n] = s['labels']
        if 'stream_episode' in samples[0]:
            if len(samples) != 1 or any('timeline' in s for s in samples):
                raise ValueError('Streaming text QA currently uses microbatch 1, no sidecar')
            result['stream_episodes'] = [s['stream_episode'] for s in samples]
            return result
        length = max(s['timeline']['embeddings'].shape[0] for s in samples)
        for name in ('embeddings','valid_mask','token_kinds','turn_ids','segment_ids','order_ids','oracle_mask'):
            example = samples[0]['timeline'][name]
            output = example.new_zeros((len(samples), length, *example.shape[1:]))
            for i,s in enumerate(samples):
                value = s['timeline'][name]
                output[i,:value.shape[0]] = value
            result['timeline_'+name] = output
        return result

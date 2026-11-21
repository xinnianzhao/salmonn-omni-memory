"""File-fed streaming input, alongside (not replacing) embedding sidecars.

Descriptors contain paths/text only. Encoding runs in the model process on its
GPU, never in DataLoader workers. Gold answers never enter the stream resolver.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

from torch.utils.data import Dataset


@lru_cache(maxsize=3)
def _read_plan(path, mtime_ns, size):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=3)
def _read_history_catalog(path, mtime_ns, size, expected_sha256):
    """Multi-query interface: store paths/text once per history, never gold QA."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('Shared history catalog changed after preparation')
    return json.loads(payload)


@contextmanager
def open_episode(record):
    if record['source_type'] == 'conversation_catalog':
        path = Path(record['history_catalog']); stat = path.stat()
        histories = _read_history_catalog(str(path), stat.st_mtime_ns, stat.st_size,
                                          record['history_catalog_sha256'])
        source = histories[record['history_id']]
        query = record['query']
        if (query.get('id') != record['id'] or len(query.get('text', [])) != 1
                or set(query['text'][0]) != {'user', 'user_path'}):
            raise ValueError('Multi-query stream must contain only the current spoken question')
        # Each QA starts a NEW memory session from the same original history.
        # Other questions/gold answers never enter the shared history catalog.
        yield {**source, 'id': record['id']}, query
        return
    if record['source_type'] == 'conversation':
        # Generic path for native GigaSpeech-style history/query descriptors.
        # The timeline builder accepts only the final user query, not its gold.
        yield record['history'], record['query']
        return
    raise ValueError('Unknown streaming audio source')



class StreamingQADataset(Dataset):
    def __init__(self, upstream_dataset, manifest_path, *, clock_delta=.08):
        self.upstream_dataset = upstream_dataset
        self.clock_delta = float(clock_delta)
        self._allocation_audio_headers = {}
        self.data = upstream_dataset.data
        self.records = {}
        for line in Path(manifest_path).read_text().splitlines():
            r = json.loads(line); index = r['index']
            if index in self.records or r.get('timeline_scope') != 'history_and_query':
                raise ValueError('Duplicate/invalid streaming record')
            self.records[index] = r
        if set(self.records) != set(range(len(self.data))):
            raise ValueError('Streaming manifest must cover every QA exactly once')
        for i,q in enumerate(self.data):
            if (self.records[i]['id'] != q['id'] or q['metadata']['sample_scope'] != 'causal_answer_only'
                    or len(q.get('text',[])) != 1):
                raise ValueError('Streaming/answer alignment failed')

    def __len__(self):
        return len(self.data)

    def __getitem__(self,index):
        sample = dict(self.upstream_dataset[index])
        sample['stream_episode'] = self.records[index]
        sample['memory_target_answer'] = self.data[index]['metadata']['target_answer']
        return sample

    def load_timeline_kinds_for_index(self, index):
        """CPU-only replay-depth indexing; no waveform/encoder feature cache.

        Runtime fixes can invalidate manifest update counts while leaving the
        audio/text layout unchanged. Rebuild kinds from the real tokenizer and
        WAV headers so grouped DDP sampling follows the CURRENT allocator.
        Only history + current spoken query are visible; gold remains excluded.
        """
        import torch
        import wave
        from .timeline_stream import stream_layout_kinds
        with open_episode(self.records[index]) as (history, query):
            turns = history['old_turns'] + [dict(
                user_path=query['text'][0]['user_path'], _timeline_query_only=True)]
            for turn in turns:
                for key in ('user_path', 'assistant_path'):
                    path = turn.get(key)
                    if path and path not in self._allocation_audio_headers:
                        try:
                            with wave.open(str(path), 'rb') as audio:
                                value = (audio.getnframes(), audio.getframerate())
                        except wave.Error:
                            import soundfile as sf
                            info = sf.info(path)
                            value = (info.frames, info.samplerate)
                        self._allocation_audio_headers[path] = value
            kinds = list(stream_layout_kinds(turns, self.upstream_dataset.tokenizer,
                                             self._allocation_audio_headers, self.clock_delta))
        expected = self.records[index].get('timeline_tokens')
        if expected is not None and len(kinds) != expected:
            raise ValueError('Audio/text timeline changed since preparation: ' + self.records[index]['id'])
        token_kinds = torch.tensor(kinds, dtype=torch.long, device='cpu')
        return token_kinds, torch.ones_like(token_kinds, dtype=torch.bool)

    def compose_stream_for_query(self,index,*,history_index):
        # These controls require independent source resolution, not embedding
        # concatenation. Keep unsupported controls explicit in this first path.
        if history_index == index:
            return self.records[index]
        raise NotImplementedError('Streaming null/swap controls are not yet implemented')

"""Bounded embedding stream with the established conv_ttt interleaving.

Reuse SALMONN encoding/chunk allocation from the sidecar extractor. We retain
per-turn CPU waveform/Fbank preprocessing for numerical parity, but never
concatenate history embeddings or write a feature cache. Writer autograd is
owned by the consumer, outside every frozen-encoder context.
"""
from __future__ import annotations

import itertools
import torch

from .serialization import TimelineEmbeddingBatch, TimelineTokenKind as K


class ConvTimelineStream:
    def __init__(self,history,query,tokenizer,model,embed_tokens,fbank,delta,device,*,
                 echo_ratio=1.,chunk_tokens=512,audio_iterator=None,train_speech_adapter=False):
        self.history,self.query,self.tokenizer = history,query,tokenizer
        self.model,self.embed_tokens,self.fbank = model,embed_tokens,fbank
        self.delta,self.device = delta,device
        self.echo_ratio,self.chunk_tokens = echo_ratio,chunk_tokens
        self.audio_iterator = audio_iterator
        self.train_speech_adapter = train_speech_adapter
        self.stats = {'timeline_tokens':0,'query_start_position':None,
                      'assistant_playback_tokens':0,'max_audio_chunk_seconds':0.,
                      'simple_mode_echo_ratio':echo_ratio,'assistant_echo_ttt_write':False}

    def _embed(self,ids):
        # no_grad (not inference_mode): these constants are valid inputs to a
        # differentiable writer. Exit the context BEFORE yielding to it.
        with torch.no_grad():
            target = self.device if self.train_speech_adapter else 'cpu'
            return self.embed_tokens(torch.tensor(ids,device=self.device,dtype=torch.long)).detach().to(target,torch.bfloat16)

    def _emit(self,embeddings,kinds,turn,segment,oracle=False):
        for start in range(0,len(kinds),self.chunk_tokens):
            stop = min(start+self.chunk_tokens,len(kinds)); n=stop-start
            offset=self.stats['timeline_tokens']; self.stats['timeline_tokens']+=n
            kk=kinds[start:stop].to(self.device)
            self.stats['assistant_playback_tokens']+=int(kk.eq(int(K.ASSISTANT_PLAYBACK_CLOCK)).sum())
            yield TimelineEmbeddingBatch(
                embeddings=embeddings[start:stop].to(self.device).unsqueeze(0),
                token_kinds=kk.unsqueeze(0),
                turn_ids=torch.full((1,n),turn,device=self.device,dtype=torch.long),
                segment_ids=torch.full((1,n),segment,device=self.device,dtype=torch.long),
                order_ids=torch.arange(offset,offset+n,device=self.device).unsqueeze(0),
                valid_mask=torch.ones(1,n,device=self.device,dtype=torch.bool),
                oracle_mask=(oracle[start:stop].to(self.device).unsqueeze(0) if torch.is_tensor(oracle)
                             else torch.full((1,n),oracle,device=self.device,dtype=torch.bool)))

    def _tokens(self,ids,turn,segment,kind=K.TURN_BOUNDARY):
        if ids:
            yield from self._emit(self._embed(ids),torch.full((len(ids),),int(kind)),turn,segment)

    def _audio(self,path,scale=1.):
        from pathlib import Path
        from scripts.extract_timeline import iter_encoded_audio
        factory=self.audio_iterator or iter_encoded_audio
        options = {'train_speech_adapter': True} if self.train_speech_adapter else {}
        for block,seconds,total in factory(self.model,self.fbank,Path(path),self.delta,self.device,waveform_scale=scale,**options):
            self.stats['max_audio_chunk_seconds']=max(self.stats['max_audio_chunk_seconds'],seconds)
            yield (block.to(self.device) if self.train_speech_adapter else block), total

    def __iter__(self):
        from scripts.extract_timeline import combined_conv_v2_turns, token_ids, evidence_roles_for_turn
        if self.stats['timeline_tokens']:
            raise RuntimeError('A timeline stream is single-use')
        turns,max_old = combined_conv_v2_turns(self.history,self.query)
        tok=lambda text:token_ids(self.tokenizer,text)
        state_id=self.tokenizer.convert_tokens_to_ids('<|think|>')
        eot_id=self.tokenizer.convert_tokens_to_ids('<|eot_id|>')
        if state_id is None or state_id<0 or eot_id is None or eot_id<0:
            raise ValueError('Missing native duplex control tokens')
        state=self._embed([state_id])[0]
        uh=tok('<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>')
        ah=tok('<|start_header_id|>assistant<|end_header_id|>\n\n')
        eos=tok('<|end_of_speech|>')
        yield from self._tokens(tok('<|begin_of_text|>'),int(turns[0].get('turn_id',1)),0)
        for local,turn in enumerate(turns,1):
            tid=int(turn.get('turn_id',local)); us=2*tid; ass=us+1
            roles=evidence_roles_for_turn(self.history,turn,tid,'none') if tid<=max_old else set()
            query_only=bool(turn.get('_timeline_query_only',False))
            if query_only:
                self.stats['query_start_position']=self.stats['timeline_tokens']
            first=True
            for audio,_ in self._audio(turn['user_path']):
                if first and audio.shape[0]:
                    yield from self._emit(audio[:1],torch.tensor([int(K.USER_AUDIO)]),tid,us,'user' in roles)
                    yield from self._tokens(uh,tid,us)
                    audio=audio[1:];first=False
                if not len(audio):continue
                x=torch.stack((audio,state.expand_as(audio)),dim=1).flatten(0,1)
                kinds=torch.tensor([int(K.USER_AUDIO),int(K.DENSE_STATE)]).repeat(len(audio))
                yield from self._emit(x,kinds,tid,us,kinds.eq(int(K.USER_AUDIO)) & ('user' in roles))
            if query_only:continue
            text=tok(str(turn.get('assistant') or ''))
            yield from self._tokens(ah,tid,ass)
            path=str(turn.get('assistant_path') or '').strip()
            if path:
                stream=iter(self._audio(path,self.echo_ratio))
                first_block,total=next(stream)
                blocks=itertools.chain([(first_block,total)],stream)
                length=max(total,len(text)+2,2)
            else:
                length=max(2,len(text)+2);total=length
                blocks=iter([(state.expand(length,-1),length)])
            lexical=self._embed(text) if text else state.new_zeros(0,state.numel())
            offset=0
            def interleave(audio,offset):
                n=len(audio);p=torch.arange(offset,offset+n)
                targets=state.expand(n,-1).clone(); kinds=torch.full((n,),int(K.DENSE_STATE))
                lexical_mask=p<len(text)
                targets[lexical_mask]=lexical[p[lexical_mask]];kinds[lexical_mask]=int(K.ASSISTANT_TEXT)
                if bool(p.eq(len(text)).any()):
                    targets[p.eq(len(text))]=self._embed([eot_id])[0]
                    kinds[p.eq(len(text))]=int(K.TURN_BOUNDARY)
                final=offset+n==length
                if final:
                    # The last clock position is followed by EOS then STATE,
                    # not a single target. Keep the exact sidecar convention.
                    audio_tail=audio[-1:];audio=audio[:-1];targets=targets[:-1];kinds=kinds[:-1]
                x=torch.stack((audio,targets),dim=1).flatten(0,1)
                kk=torch.stack((torch.full_like(kinds,int(K.ASSISTANT_PLAYBACK_CLOCK)),kinds),dim=1).flatten()
                yield from self._emit(x,kk,tid,ass,kk.eq(int(K.ASSISTANT_TEXT)) & ('assistant' in roles))
                if final:
                    yield from self._emit(audio_tail,torch.tensor([int(K.ASSISTANT_PLAYBACK_CLOCK)]),tid,ass)
                    yield from self._tokens(eos,tid,ass)
                    yield from self._emit(state[None],torch.tensor([int(K.DENSE_STATE)]),tid,ass)
            for audio,_ in blocks:
                yield from interleave(audio,offset);offset+=len(audio)
            if offset<length:
                yield from interleave(state.expand(length-offset,-1),offset)
        if self.stats['query_start_position'] is None:
            raise ValueError('Stream must include one current query and exclude its answer')


def stream_layout_kinds(turns,tokenizer,frame_counts,delta=.08):
    """Small metadata-only CPU iterator for exact DDP allocator accounting.

    frame_counts maps user/assistant paths to (frames, sample_rate). No waveform
    or encoder tensors are created, and no eviction boundary is stored.
    """
    from scripts.extract_timeline import token_ids
    tok=lambda s:token_ids(tokenizer,s)
    yield from itertools.repeat(int(K.TURN_BOUNDARY),len(tok('<|begin_of_text|>')))
    uh=tok('<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>')
    ah=tok('<|start_header_id|>assistant<|end_header_id|>\n\n')
    eos=tok('<|end_of_speech|>')
    def count(path):
        frames,rate=frame_counts[path]
        return max(1,int((frames/rate)//delta))
    for t in turns:
        yield int(K.USER_AUDIO)
        yield from itertools.repeat(int(K.TURN_BOUNDARY),len(uh))
        for _ in range(count(t['user_path'])-1):
            yield int(K.USER_AUDIO);yield int(K.DENSE_STATE)
        if t.get('_timeline_query_only'):continue
        text=tok(str(t.get('assistant') or ''));L=len(text)
        N=max(2,L+2,count(t['assistant_path']) if t.get('assistant_path') else 0)
        yield from itertools.repeat(int(K.TURN_BOUNDARY),len(ah))
        for p in range(N):
            yield int(K.ASSISTANT_PLAYBACK_CLOCK)
            if p<L:yield int(K.ASSISTANT_TEXT)
            elif p==N-1:
                yield from itertools.repeat(int(K.TURN_BOUNDARY),len(eos));yield int(K.DENSE_STATE)
            elif p==L:yield int(K.TURN_BOUNDARY)
            else:yield int(K.DENSE_STATE)


def stream_layout_counts(turns,tokenizer,frame_counts,delta=.08):
    """Exact layout sizes without a per-position allocator scan.

    Reader-only DDP needs no matched recurrent gradient depth. Return write
    eligibility, NOT a fabricated update/commit count; those are measured by
    the real session at runtime.
    """
    from scripts.extract_timeline import token_ids
    tok=lambda s:token_ids(tokenizer,s)
    positions=writes=len(tok('<|begin_of_text|>'))
    hu=len(tok('<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>'))
    ha=len(tok('<|start_header_id|>assistant<|end_header_id|>\n\n'))
    eos=len(tok('<|end_of_speech|>'))
    for t in turns:
        f,r=frame_counts[t['user_path']];nu=max(1,int((f/r)//delta))
        positions+=2*nu-1+hu;writes+=nu+hu
        if t.get('_timeline_query_only'):continue
        L=len(tok(str(t.get('assistant') or '')))
        f,r=frame_counts[t['assistant_path']] if t.get('assistant_path') else (0,1)
        na=max(2,L+2,int((f/r)//delta))
        positions+=ha+2*na+eos;writes+=ha+L+1+eos
    return positions,writes

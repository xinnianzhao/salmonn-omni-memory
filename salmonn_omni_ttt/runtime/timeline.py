"""Online SALMONN speech emission and conv_ttt timeline construction.

The upstream ``salmonn-omni-dev`` causal encoder does not expose an incremental
encoder-cache API. Its demo refreshes features from the accumulated waveform and
re-arms ``lazy_encode``. ``CumulativeSalmonnSpeechStream`` deliberately follows
that contract: re-encode the current utterance prefix, verify that previously
emitted causal embeddings are stable, and return only the new suffix.

``ConvTTTOnlineTimelineBuilder`` then assigns the same token kinds, segments and
strict order IDs used by offline conv_ttt timeline extraction. No RAW/HANDOFF
decision is made here; ``DuplexMemorySession`` remains the sole allocator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch

from ..data.serialization import TimelineEmbeddingBatch, TimelineTokenKind


FeatureExtractor = Callable[..., torch.Tensor]


@dataclass(frozen=True)
class SpeechStreamStats:
    """Accounting for one accumulated upstream speech-encoder stream."""

    encoder_calls: int
    emitted_tokens: int
    received_samples: int
    received_seconds: float
    last_feature_frames: int


class CumulativeSalmonnSpeechStream:
    """Turn waveform chunks into newly available SALMONN speech embeddings.

    The stream owns exactly one utterance. Call :meth:`reset` between turns.
    Audio is accumulated on CPU like the upstream demo, while extracted FBank
    features are moved to the configured model device for ``encode_speech``.
    """

    def __init__(
        self,
        model: Any,
        feature_extractor: Any,
        *,
        delta_seconds: float,
        sample_rate: int = 16000,
        device: Optional[torch.device] = None,
        stable_lag_tokens: int = 1,
        verify_causal_prefix: bool = True,
        prefix_atol: float = 1.0e-4,
        prefix_rtol: float = 1.0e-3,
    ) -> None:
        if delta_seconds <= 0:
            raise ValueError("delta_seconds must be positive")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if stable_lag_tokens < 0:
            raise ValueError("stable_lag_tokens must be non-negative")
        base_model = getattr(model, "base_model", model)
        if not callable(getattr(base_model, "encode_speech", None)):
            raise TypeError("The upstream model must expose encode_speech")
        extract = getattr(feature_extractor, "extract", feature_extractor)
        if not callable(extract):
            raise TypeError("feature_extractor must be callable or expose extract")
        self.model = base_model
        self.extract_features: FeatureExtractor = extract
        self.delta_seconds = float(delta_seconds)
        self.sample_rate = int(sample_rate)
        self.device = device or self._model_device(base_model)
        # The Transformer is causal, but the upstream FBank/subsampling front
        # end can revise its newest boundary output when more PCM arrives.
        # Keep that suffix private until the following clock, then verify it.
        self.stable_lag_tokens = int(stable_lag_tokens)
        self.verify_causal_prefix = bool(verify_causal_prefix)
        self.prefix_atol = float(prefix_atol)
        self.prefix_rtol = float(prefix_rtol)
        hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size", 0))
        if hidden_size <= 0:
            raise ValueError("The upstream model config must define hidden_size")
        self.hidden_size = hidden_size
        self.reset()

    @staticmethod
    def _model_device(model: Any) -> torch.device:
        try:
            return next(model.parameters()).device
        except (AttributeError, StopIteration):
            return torch.device("cpu")

    @staticmethod
    def _mono_cpu(waveform: torch.Tensor) -> torch.Tensor:
        value = torch.as_tensor(waveform).detach()
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2 or value.shape[0] != 1:
            raise ValueError("Streaming waveform chunks must have shape [1, samples]")
        return value.to(device="cpu", dtype=torch.float32).contiguous()

    def reset(self) -> None:
        """Start a new utterance without changing model parameters."""

        self._env_waveform = torch.zeros(1, 0, dtype=torch.float32)
        self._assist_waveform = torch.zeros(1, 0, dtype=torch.float32)
        self._cached_embeddings: Optional[torch.Tensor] = None
        self._emitted_tokens = 0
        self._encoder_calls = 0
        self._last_feature_frames = 0
        self._finalized = False

    @property
    def finalized(self) -> bool:
        return self._finalized

    @property
    def has_audio(self) -> bool:
        return self._env_waveform.shape[1] > 0

    def _empty_embeddings(self) -> torch.Tensor:
        if self._cached_embeddings is not None:
            return self._cached_embeddings[:0]
        return torch.zeros(
            0,
            self.hidden_size,
            device=self.device,
            dtype=torch.float32,
        )

    def _features(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(
            waveform.squeeze(0),
            sampling_rate=self.sample_rate,
        )
        features = torch.as_tensor(features)
        if features.ndim != 2 or features.shape[0] <= 0:
            raise ValueError("The upstream feature extractor returned no FBank frames")
        return features

    @torch.inference_mode()
    def append_waveform(
        self,
        env_chunk: torch.Tensor,
        *,
        assist_chunk: Optional[torch.Tensor] = None,
        sample_rate: Optional[int] = None,
        final: bool = False,
    ) -> torch.Tensor:
        """Append PCM and return only newly stable adapted speech embeddings.

        This mirrors the upstream demo's accumulated-feature refresh. The caller
        must resample before this method; silently resampling here would make
        offline extraction and live capture use different feature boundaries.
        """

        if self._finalized:
            raise RuntimeError("Cannot append to a finalized speech stream")
        observed_rate = self.sample_rate if sample_rate is None else int(sample_rate)
        if observed_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz audio, received {observed_rate} Hz"
            )
        env = self._mono_cpu(env_chunk)
        assist = torch.zeros_like(env) if assist_chunk is None else self._mono_cpu(
            assist_chunk
        )
        if assist.shape[1] != env.shape[1]:
            raise ValueError("Environment and assistant chunks must be sample-aligned")
        if env.shape[1]:
            self._env_waveform = torch.cat((self._env_waveform, env), dim=1)
            self._assist_waveform = torch.cat(
                (self._assist_waveform, assist), dim=1
            )

        total_samples = int(self._env_waveform.shape[1])
        available_tokens = int(
            total_samples / self.sample_rate / self.delta_seconds
        )
        if final and total_samples:
            # Match offline extraction for utterances shorter than one clock.
            available_tokens = max(1, available_tokens)
        publish_tokens = (
            available_tokens
            if final
            else max(0, available_tokens - self.stable_lag_tokens)
        )
        if publish_tokens <= self._emitted_tokens:
            self._finalized = bool(final)
            return self._empty_embeddings()

        env_features = self._features(self._env_waveform)
        assist_features = self._features(self._assist_waveform)
        if env_features.shape != assist_features.shape:
            raise RuntimeError("Environment and assistant FBank streams diverged")
        self._last_feature_frames = int(env_features.shape[0])
        env_features = env_features.unsqueeze(0).to(self.device)
        assist_features = assist_features.unsqueeze(0).to(self.device)
        lengths = torch.tensor(
            [env_features.shape[1]],
            device=self.device,
            dtype=torch.long,
        )
        if bool(getattr(self.model, "lazy_encode", False)):
            # Exact upstream evaluate_hf.py refresh contract.
            self.model.need_encode = True
        encoded = self.model.encode_speech(
            env_features,
            lengths,
            assist_features,
            lengths.clone(),
            [available_tokens],
        )
        if encoded.ndim != 2 or encoded.shape != (
            available_tokens,
            self.hidden_size,
        ):
            raise RuntimeError(
                "Upstream encode_speech returned shape "
                f"{tuple(encoded.shape)}, expected "
                f"({available_tokens}, {self.hidden_size})"
            )
        encoded = encoded.detach()
        if self._cached_embeddings is not None and self.verify_causal_prefix:
            previous = self._cached_embeddings[: self._emitted_tokens].to(
                device=encoded.device,
                dtype=encoded.dtype,
            )
            observed = encoded[: self._emitted_tokens]
            if not torch.allclose(
                observed,
                previous,
                atol=self.prefix_atol,
                rtol=self.prefix_rtol,
            ):
                max_drift = float((observed.float() - previous.float()).abs().max())
                raise RuntimeError(
                    "Previously emitted SALMONN embeddings changed after a new "
                    f"audio chunk (max drift={max_drift:.6g})"
                )
        new_embeddings = encoded[self._emitted_tokens : publish_tokens]
        self._cached_embeddings = encoded
        self._emitted_tokens = publish_tokens
        self._encoder_calls += 1
        self._finalized = bool(final)
        return new_embeddings

    def stats(self) -> SpeechStreamStats:
        samples = int(self._env_waveform.shape[1])
        return SpeechStreamStats(
            encoder_calls=self._encoder_calls,
            emitted_tokens=self._emitted_tokens,
            received_samples=samples,
            received_seconds=samples / self.sample_rate,
            last_feature_frames=self._last_feature_frames,
        )


class OnlineTimelineBuilder:
    """Assign causal metadata and order IDs to newly emitted embeddings."""

    def __init__(self, hidden_size: int) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.hidden_size = int(hidden_size)
        self.reset()

    def reset(self) -> None:
        self.next_order_id = 0

    def append_embeddings(
        self,
        embeddings: torch.Tensor,
        *,
        token_kind: TimelineTokenKind,
        turn_id: int,
        segment_id: int,
        oracle: bool = False,
    ) -> TimelineEmbeddingBatch:
        """Wrap one chronological event block without changing its embeddings."""

        value = torch.as_tensor(embeddings)
        if value.ndim == 2:
            value = value.unsqueeze(0)
        if value.ndim != 3 or value.shape[0] != 1:
            raise ValueError("Online events must have shape [tokens, hidden]")
        if value.shape[-1] != self.hidden_size:
            raise ValueError("Online event embeddings have an incompatible width")
        length = int(value.shape[1])
        device = value.device
        orders = torch.arange(
            self.next_order_id,
            self.next_order_id + length,
            device=device,
            dtype=torch.long,
        ).unsqueeze(0)
        self.next_order_id += length
        result = TimelineEmbeddingBatch(
            embeddings=value,
            token_kinds=torch.full(
                (1, length), int(token_kind), device=device, dtype=torch.long
            ),
            turn_ids=torch.full(
                (1, length), int(turn_id), device=device, dtype=torch.long
            ),
            segment_ids=torch.full(
                (1, length), int(segment_id), device=device, dtype=torch.long
            ),
            order_ids=orders,
            valid_mask=torch.ones(1, length, device=device, dtype=torch.bool),
            oracle_mask=torch.full(
                (1, length), bool(oracle), device=device, dtype=torch.bool
            ),
        )
        result.validate()
        return result


class ConvTTTOnlineTimelineBuilder(OnlineTimelineBuilder):
    """Incrementally reproduce the checkpoint's conv_v2 timeline ordering."""

    def __init__(
        self,
        hidden_size: int,
        *,
        begin_embeddings: torch.Tensor,
        user_header_embeddings: torch.Tensor,
        assistant_header_embeddings: torch.Tensor,
        state_embedding: torch.Tensor,
        eot_embeddings: Optional[torch.Tensor] = None,
        end_of_speech_embeddings: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(hidden_size)
        self.begin_embeddings = self._control(begin_embeddings, "begin")
        self.user_header_embeddings = self._control(
            user_header_embeddings, "user header"
        )
        self.assistant_header_embeddings = self._control(
            assistant_header_embeddings, "assistant header"
        )
        self.state_embedding = self._control(state_embedding, "state")
        if self.state_embedding.shape[0] != 1:
            raise ValueError("state_embedding must contain exactly one token")
        self.eot_embeddings = (
            None if eot_embeddings is None else self._control(eot_embeddings, "EOT")
        )
        self.end_of_speech_embeddings = (
            None
            if end_of_speech_embeddings is None
            else self._control(end_of_speech_embeddings, "end-of-speech")
        )
        self.reset()

    @classmethod
    @torch.inference_mode()
    def from_upstream(
        cls,
        tokenizer: Any,
        embed_tokens: Any,
        *,
        device: Optional[torch.device] = None,
    ) -> "ConvTTTOnlineTimelineBuilder":
        """Build controls with the exact strings used by offline extraction."""

        if device is None:
            try:
                device = next(embed_tokens.parameters()).device
            except (AttributeError, StopIteration):
                weight = getattr(embed_tokens, "weight", None)
                device = (
                    weight.device
                    if torch.is_tensor(weight)
                    else torch.device("cpu")
                )

        def tokenize(text: str) -> list[int]:
            values = tokenizer(
                text,
                padding=False,
                return_token_type_ids=False,
                add_special_tokens=False,
            )["input_ids"]
            if torch.is_tensor(values):
                values = values.flatten().tolist()
            return [int(value) for value in values]

        def special_id(token: str) -> int:
            value = tokenizer.convert_tokens_to_ids(token)
            if value is None or int(value) < 0:
                raise ValueError(f"Tokenizer does not define {token}")
            return int(value)

        def embed(ids: Sequence[int]) -> torch.Tensor:
            if not ids:
                raise ValueError("A conv_ttt control string produced no token IDs")
            token_ids = torch.tensor(list(ids), dtype=torch.long, device=device)
            value = embed_tokens(token_ids).detach()
            if value.ndim != 2:
                raise ValueError("Decoder embeddings must have shape [tokens, hidden]")
            return value

        begin = embed(tokenize("<|begin_of_text|>"))
        user_header = embed(
            tokenize(
                "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
            )
        )
        assistant_header = embed(
            tokenize("<|start_header_id|>assistant<|end_header_id|>\n\n")
        )
        state = embed((special_id("<|think|>"),))
        eot = embed((special_id("<|eot_id|>"),))
        end_of_speech = embed(tokenize("<|end_of_speech|>"))
        return cls(
            int(begin.shape[-1]),
            begin_embeddings=begin,
            user_header_embeddings=user_header,
            assistant_header_embeddings=assistant_header,
            state_embedding=state,
            eot_embeddings=eot,
            end_of_speech_embeddings=end_of_speech,
        )

    def _control(self, value: torch.Tensor, name: str) -> torch.Tensor:
        tensor = torch.as_tensor(value).detach()
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim != 2 or tensor.shape[-1] != self.hidden_size:
            raise ValueError(f"{name} embeddings must have shape [tokens, hidden]")
        return tensor

    def _clock(self, value: torch.Tensor) -> torch.Tensor:
        tensor = self._control(value, "assistant clock")
        if tensor.shape[0] != 1:
            raise ValueError("An assistant clock must contain exactly one token")
        return tensor

    def reset(self) -> None:
        super().reset()
        self._conversation_started = False
        self._phase = "idle"
        self._turn_id: Optional[int] = None
        self._segment_id: Optional[int] = None
        self._user_audio_tokens = 0

    def _event(
        self,
        embeddings: torch.Tensor,
        kind: TimelineTokenKind,
        *,
        oracle: bool = False,
    ) -> TimelineEmbeddingBatch:
        if self._turn_id is None or self._segment_id is None:
            raise RuntimeError("No online timeline turn is active")
        return self.append_embeddings(
            embeddings,
            token_kind=kind,
            turn_id=self._turn_id,
            segment_id=self._segment_id,
            oracle=oracle,
        )

    @staticmethod
    def concatenate(
        batches: Sequence[TimelineEmbeddingBatch],
    ) -> Optional[TimelineEmbeddingBatch]:
        values = [batch for batch in batches if batch.embeddings.shape[1] > 0]
        if not values:
            return None
        oracle = None
        if all(batch.oracle_mask is not None for batch in values):
            oracle = torch.cat(
                [batch.oracle_mask for batch in values if batch.oracle_mask is not None],
                dim=1,
            )
        result = TimelineEmbeddingBatch(
            embeddings=torch.cat([batch.embeddings for batch in values], dim=1),
            token_kinds=torch.cat([batch.token_kinds for batch in values], dim=1),
            turn_ids=torch.cat([batch.turn_ids for batch in values], dim=1),
            segment_ids=torch.cat([batch.segment_ids for batch in values], dim=1),
            order_ids=torch.cat([batch.order_ids for batch in values], dim=1),
            valid_mask=torch.cat([batch.valid_mask for batch in values], dim=1),
            oracle_mask=oracle,
        )
        result.validate()
        return result

    def start_user_turn(self, turn_id: int) -> Optional[TimelineEmbeddingBatch]:
        if self._phase != "idle":
            raise RuntimeError("The previous conv_ttt turn is still active")
        self._phase = "user"
        self._turn_id = int(turn_id)
        self._segment_id = 2 * int(turn_id)
        self._user_audio_tokens = 0
        if self._conversation_started:
            return None
        self._conversation_started = True
        # Offline conv_ttt extraction assigns the one conversation-begin
        # control to segment zero, independently of the first turn number.
        return self.append_embeddings(
            self.begin_embeddings,
            token_kind=TimelineTokenKind.TURN_BOUNDARY,
            turn_id=self._turn_id,
            segment_id=0,
        )

    def append_user_audio(
        self,
        embeddings: torch.Tensor,
        *,
        oracle: bool = False,
    ) -> Optional[TimelineEmbeddingBatch]:
        if self._phase != "user":
            raise RuntimeError("User audio arrived outside a user turn")
        value = torch.as_tensor(embeddings)
        if value.ndim == 3 and value.shape[0] == 1:
            value = value[0]
        if value.ndim != 2 or value.shape[-1] != self.hidden_size:
            raise ValueError("User speech embeddings have an incompatible shape")
        batches = []
        for token in value:
            batches.append(
                self._event(
                    token.unsqueeze(0),
                    TimelineTokenKind.USER_AUDIO,
                    oracle=oracle,
                )
            )
            if self._user_audio_tokens == 0:
                batches.append(
                    self._event(
                        self.user_header_embeddings.to(token),
                        TimelineTokenKind.TURN_BOUNDARY,
                    )
                )
            else:
                batches.append(
                    self._event(
                        self.state_embedding.to(token),
                        TimelineTokenKind.DENSE_STATE,
                    )
                )
            self._user_audio_tokens += 1
        return self.concatenate(batches)

    def finish_user_turn(self) -> None:
        if self._phase != "user" or self._user_audio_tokens <= 0:
            raise RuntimeError("A conv_ttt user turn requires speech embeddings")
        self._phase = "between"

    def start_assistant_turn(self) -> TimelineEmbeddingBatch:
        if self._phase != "between" or self._turn_id is None:
            raise RuntimeError("Assistant turn must follow one completed user turn")
        self._phase = "assistant"
        self._segment_id = 2 * self._turn_id + 1
        return self._event(
            self.assistant_header_embeddings,
            TimelineTokenKind.TURN_BOUNDARY,
        )

    def append_assistant_clock(
        self,
        clock_embedding: torch.Tensor,
        *,
        text_embedding: Optional[torch.Tensor] = None,
        oracle_text: bool = False,
    ) -> TimelineEmbeddingBatch:
        """Append one assistant audio clock followed by text or dense state."""

        if self._phase != "assistant":
            raise RuntimeError("Assistant clock arrived outside an assistant turn")
        clock = self._clock(clock_embedding)
        batches = [
            self._event(
                clock,
                TimelineTokenKind.ASSISTANT_PLAYBACK_CLOCK,
            )
        ]
        if text_embedding is None:
            batches.append(
                self._event(
                    self.state_embedding.to(clock),
                    TimelineTokenKind.DENSE_STATE,
                )
            )
        else:
            value = torch.as_tensor(text_embedding)
            if value.ndim == 3 and value.shape[0] == 1:
                value = value[0]
            if value.ndim != 2 or value.shape[0] != 1:
                raise ValueError("One assistant clock accepts at most one text token")
            batches.append(
                self._event(
                    value,
                    TimelineTokenKind.ASSISTANT_TEXT,
                    oracle=oracle_text,
                )
            )
        result = self.concatenate(batches)
        assert result is not None
        return result

    def append_assistant_eot_clock(
        self,
        clock_embedding: torch.Tensor,
    ) -> TimelineEmbeddingBatch:
        if self.eot_embeddings is None:
            raise RuntimeError("No EOT embedding was configured")
        if self._phase != "assistant":
            raise RuntimeError("Assistant EOT arrived outside an assistant turn")
        clock = self._clock(clock_embedding)
        result = self.concatenate(
            (
                self._event(
                    clock,
                    TimelineTokenKind.ASSISTANT_PLAYBACK_CLOCK,
                ),
                self._event(
                    self.eot_embeddings.to(clock),
                    TimelineTokenKind.TURN_BOUNDARY,
                ),
            )
        )
        assert result is not None
        return result

    def finish_assistant_turn(
        self,
        clock_embedding: torch.Tensor,
    ) -> TimelineEmbeddingBatch:
        if self.end_of_speech_embeddings is None:
            raise RuntimeError("No end-of-speech embedding was configured")
        if self._phase != "assistant":
            raise RuntimeError("Cannot finish an inactive assistant turn")
        clock = self._clock(clock_embedding)
        result = self.concatenate(
            (
                self._event(clock, TimelineTokenKind.ASSISTANT_PLAYBACK_CLOCK),
                self._event(
                    self.end_of_speech_embeddings.to(clock),
                    TimelineTokenKind.TURN_BOUNDARY,
                ),
                self._event(
                    self.state_embedding.to(clock),
                    TimelineTokenKind.DENSE_STATE,
                ),
            )
        )
        self._phase = "idle"
        self._turn_id = None
        self._segment_id = None
        assert result is not None
        return result


class OnlineTimelineRuntime:
    """Connect accumulated SALMONN speech directly to the causal TTT runtime."""

    def __init__(
        self,
        causal_runtime: Any,
        timeline_builder: ConvTTTOnlineTimelineBuilder,
        speech_stream: CumulativeSalmonnSpeechStream,
    ) -> None:
        if timeline_builder.hidden_size != speech_stream.hidden_size:
            raise ValueError("Speech encoder and timeline builder widths disagree")
        if not callable(getattr(causal_runtime, "append_stream", None)):
            raise TypeError("causal_runtime must expose append_stream")
        self.causal_runtime = causal_runtime
        self.timeline_builder = timeline_builder
        self.speech_stream = speech_stream

    def _append(
        self,
        timeline: Optional[TimelineEmbeddingBatch],
    ) -> Optional[Any]:
        if timeline is None or timeline.embeddings.shape[1] == 0:
            return None
        return self.causal_runtime.append_stream(timeline)

    def reset(self) -> None:
        self.causal_runtime.reset()
        self.timeline_builder.reset()
        self.speech_stream.reset()

    def start_user_turn(self, turn_id: int) -> Optional[Any]:
        self.speech_stream.reset()
        return self._append(self.timeline_builder.start_user_turn(turn_id))

    def append_user_waveform(
        self,
        env_chunk: torch.Tensor,
        *,
        assist_chunk: Optional[torch.Tensor] = None,
        sample_rate: Optional[int] = None,
        final: bool = False,
        oracle: bool = False,
    ) -> Optional[Any]:
        embeddings = self.speech_stream.append_waveform(
            env_chunk,
            assist_chunk=assist_chunk,
            sample_rate=sample_rate,
            final=final,
        )
        return self._append(
            self.timeline_builder.append_user_audio(embeddings, oracle=oracle)
        )

    def finish_user_turn(self) -> None:
        if not self.speech_stream.finalized:
            raise RuntimeError("Finalize the user speech stream before the turn")
        self.timeline_builder.finish_user_turn()

    def start_assistant_turn(self) -> Optional[Any]:
        """Insert the assistant header after one finalized user stream."""

        self.speech_stream.reset()
        return self._append(self.timeline_builder.start_assistant_turn())

    def append_assistant_clock(
        self,
        clock_embedding: torch.Tensor,
        *,
        text_embedding: Optional[torch.Tensor] = None,
        oracle_text: bool = False,
    ) -> Optional[Any]:
        return self._append(
            self.timeline_builder.append_assistant_clock(
                clock_embedding,
                text_embedding=text_embedding,
                oracle_text=oracle_text,
            )
        )

    def append_assistant_eot_clock(
        self,
        clock_embedding: torch.Tensor,
    ) -> Optional[Any]:
        return self._append(
            self.timeline_builder.append_assistant_eot_clock(clock_embedding)
        )

    def finish_assistant_turn(
        self,
        clock_embedding: torch.Tensor,
    ) -> Optional[Any]:
        return self._append(
            self.timeline_builder.finish_assistant_turn(clock_embedding)
        )

    def append_timeline_event(self, timeline: TimelineEmbeddingBatch) -> Any:
        """Forward assistant/control events created by the shared builder."""

        return self.causal_runtime.append_stream(timeline)

    def prefill_current(self) -> Any:
        return self.causal_runtime.prefill_current()

    def decode_next(self, **kwargs: Any) -> Any:
        return self.causal_runtime.decode_next(**kwargs)

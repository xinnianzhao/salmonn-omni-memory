"""Compatibility between SALMONN-Omni/DPO callers and public CosyVoice.

SALMONN-Omni's dataset calls a ByteDance-internal CosyVoice extension that
accepts an already-loaded 16 kHz tensor, accepts ``cpu=True``, and returns a
mapping.  Public CosyVoice accepts a path and returns a tuple.  Keep that
boundary adaptation project-local so neither upstream checkout is modified.
The inherited HTTP service also preloads reference audio, whereas public
CosyVoice inference methods load the reference path themselves.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Mapping
from types import MethodType
from typing import Any


_ORIGINAL_EXTRACTOR = "_salmonn_original_extract_speech_token"
_ORIGINAL_TTS_SAMPLER = "_salmonn_original_tts_sampling_ids"


def install_tts_min_length_compat(cosyvoice: Any) -> str:
    """Enforce Qwen2LM's existing minimum length for *all* stopping tokens.

    Public CosyVoice2's non-vLLM decoder stops on speech_token_size + {0,1,2},
    but its inherited sampling_ids(ignore_eos=True) masks only the first ID.
    Sampling either other stop ID can therefore terminate before min_len,
    including at step zero, sending an empty mel to the HiFT vocoder. Keep
    the original sampler, length schedule and post-minimum stopping behavior;
    correct only that incomplete mask, without editing the upstream checkout.
    """

    llm = cosyvoice.model.llm
    if type(llm).__name__ != "Qwen2LM" or hasattr(llm, "vllm"):
        raise RuntimeError("TTS minimum-length adapter requires non-vLLM CosyVoice2 Qwen2LM")
    expected = [int(llm.speech_token_size) + i for i in range(3)]
    if list(llm.stop_token_ids) != expected:
        raise RuntimeError("Unexpected CosyVoice2 stop-token contract")
    if hasattr(llm, _ORIGINAL_TTS_SAMPLER):
        return "qwen2_all_stop_min_length"
    original = llm.sampling_ids
    if not {"weighted_scores", "decoded_tokens", "sampling", "ignore_eos"}.issubset(
        inspect.signature(original).parameters
    ):
        raise RuntimeError("Unexpected CosyVoice2 sampling API")

    def sampling_ids(self, weighted_scores, decoded_tokens, sampling, ignore_eos=True):
        if ignore_eos:
            weighted_scores = weighted_scores.clone()
            weighted_scores[self.stop_token_ids] = -float("inf")
        return original(weighted_scores, decoded_tokens, sampling, ignore_eos=ignore_eos)

    setattr(llm, _ORIGINAL_TTS_SAMPLER, original)
    llm.sampling_ids = MethodType(sampling_ids, llm)
    return "qwen2_all_stop_min_length"


def install_tts_service_prompt_compat(server: Any, cosyvoice: Any) -> str:
    """Match the inherited HTTP service's prompt loader to the loaded model.

    Public ``prompt_wav`` methods require a filename: the frontend loads it
    separately at 16 kHz (tokens/speaker) and 24 kHz (acoustic features). Do not
    feed them the legacy service's preloaded Tensor or modify torchaudio's
    global loader. Legacy ``prompt_speech_16k`` methods keep their Tensor input.
    Inspect all three HTTP modes before changing anything, and reject unknown
    or mixed contracts at startup rather than after /health reports success.
    """

    contracts = set()
    for name in (
        "inference_zero_shot",
        "inference_cross_lingual",
        "inference_instruct2",
    ):
        method = getattr(cosyvoice, name, None)
        parameters = inspect.signature(method).parameters if callable(method) else {}
        names = set(parameters) & {"prompt_wav", "prompt_speech_16k"}
        if len(names) != 1:
            raise RuntimeError(f"Unsupported CosyVoice prompt API: {name}{tuple(parameters)}")
        contracts.update(names)
    if len(contracts) != 1:
        raise RuntimeError(f"Mixed CosyVoice prompt APIs are unsupported: {sorted(contracts)}")

    if contracts == {"prompt_speech_16k"}:
        return "tensor_16k"

    # Local service boundary only: retain the original WAV and let the public
    # frontend perform its own rate-specific loading, without a lossy roundtrip.
    server._load_prompt_wav = os.fspath
    return "path"


def _normalise_speech_tokens(result: Any, *, cpu: bool) -> dict[str, Any]:
    if isinstance(result, Mapping):
        if "speech_token" not in result or "speech_token_len" not in result:
            raise RuntimeError(
                "CosyVoice speech-token mapping lacks speech_token fields"
            )
        speech_token = result["speech_token"]
        speech_token_len = result["speech_token_len"]
    elif isinstance(result, tuple) and len(result) == 2:
        speech_token, speech_token_len = result
    else:
        raise TypeError(
            "CosyVoice _extract_speech_token must return a mapping or pair, "
            f"got {type(result).__name__}"
        )
    if cpu:
        if hasattr(speech_token, "cpu"):
            speech_token = speech_token.cpu()
        if hasattr(speech_token_len, "cpu"):
            speech_token_len = speech_token_len.cpu()
    return {
        "speech_token": speech_token,
        "speech_token_len": speech_token_len,
    }


def _extract_tensor_speech_tokens(frontend: Any, speech: Any) -> tuple[Any, Any]:
    """Run the public CosyVoice ONNX recipe on an in-memory 16 kHz tensor."""

    import numpy as np
    import torch
    import whisper

    if speech.ndim == 1:
        speech = speech.unsqueeze(0)
    if speech.ndim != 2:
        raise ValueError(
            f"CosyVoice speech tensor must have shape [C, T], got {speech.shape}"
        )
    if speech.shape[0] != 1:
        speech = speech.mean(dim=0, keepdim=True)
    if speech.shape[1] / 16000 > 30:
        raise ValueError("CosyVoice speech-token extraction is limited to 30 seconds")

    feature = whisper.log_mel_spectrogram(
        speech.detach().to(device="cpu", dtype=torch.float32),
        n_mels=128,
    )
    session = frontend.speech_tokenizer_session
    inputs = session.get_inputs()
    if len(inputs) != 2:
        raise RuntimeError(
            "Unexpected CosyVoice speech tokenizer ONNX input count: "
            f"{len(inputs)}"
        )
    token_values = session.run(
        None,
        {
            inputs[0].name: feature.detach().cpu().numpy(),
            inputs[1].name: np.array([feature.shape[2]], dtype=np.int32),
        },
    )[0].flatten().tolist()
    speech_token = torch.tensor([token_values], dtype=torch.int32)
    speech_token_len = torch.tensor([speech_token.shape[1]], dtype=torch.int32)
    return speech_token, speech_token_len


def _compatible_extract_speech_token(
    frontend: Any,
    prompt_wav: Any,
    cpu: bool = False,
) -> dict[str, Any]:
    import torch

    if torch.is_tensor(prompt_wav):
        result = _extract_tensor_speech_tokens(frontend, prompt_wav)
    else:
        result = getattr(frontend, _ORIGINAL_EXTRACTOR)(prompt_wav)
    return _normalise_speech_tokens(result, cpu=cpu)


def _disabled_extract_speech_token(
    frontend: Any,
    prompt_wav: Any,
    cpu: bool = False,
) -> dict[str, Any]:
    """Preserve dataset structure without running an unused TTS tokenizer."""

    del frontend, prompt_wav, cpu
    import torch

    return {
        "speech_token": torch.empty((1, 0), dtype=torch.int32),
        "speech_token_len": torch.zeros((1,), dtype=torch.int32),
    }


def install_dataset_speech_token_compat(
    dataset: Any,
    *,
    enabled: bool = True,
) -> bool:
    """Adapt a dataset CosyVoice frontend when it exposes the public API.

    Returns ``True`` when an adapter was installed and ``False`` when the
    loaded frontend already implements SALMONN-Omni's extended contract.
    """

    cosyvoice = getattr(dataset, "cosyvoice", None)
    frontend = getattr(cosyvoice, "frontend", None)
    extractor = getattr(frontend, "_extract_speech_token", None)
    if extractor is None:
        return False
    if hasattr(frontend, _ORIGINAL_EXTRACTOR):
        return True

    if not enabled:
        # The upstream sequence builder still needs its CosyVoice branch for
        # timing/layout, but a zero-weight objective must not tokenize every
        # assistant waveform. The model adapter drops these placeholders
        # before calling the upstream model.
        setattr(frontend, _ORIGINAL_EXTRACTOR, extractor)
        frontend._extract_speech_token = MethodType(
            _disabled_extract_speech_token,
            frontend,
        )
        return True

    parameters = inspect.signature(extractor).parameters.values()
    accepts_cpu = any(
        parameter.name == "cpu"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if accepts_cpu:
        return False

    # Dataset workers request CPU output.  Public CosyVoice otherwise chooses
    # CUDA merely because it is visible at construction time, which is unsafe
    # after DataLoader forks and wastes training-device memory.
    session = getattr(frontend, "speech_tokenizer_session", None)
    if session is None or not hasattr(session, "set_providers"):
        raise RuntimeError(
            "Public CosyVoice frontend lacks a configurable speech tokenizer session"
        )
    session.set_providers(["CPUExecutionProvider"])

    import torch

    frontend.device = torch.device("cpu")
    setattr(frontend, _ORIGINAL_EXTRACTOR, extractor)
    frontend._extract_speech_token = MethodType(
        _compatible_extract_speech_token,
        frontend,
    )
    return True

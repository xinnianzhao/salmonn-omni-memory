import math
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

from lhotse import Fbank, FbankConfig

from .transformer_encoder import LlamaAudioEncoder
from .subsampling import Conv2dSubsampling, Conv2dSubsampling4

SAMPLING_RATE = 16000
LOG_EPS = math.log(1e-10)


class AttributeDict(dict):
    def __getattr__(self, key):
        if key in self:
            return self[key]
        raise AttributeError(f"No such attribute '{key}'")

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        if key in self:
            del self[key]
            return
        raise AttributeError(f"No such attribute '{key}'")


def get_encoder_embed(params) -> nn.Module:
    if params.subsampling_factor == 2:
        return Conv2dSubsampling(idim=params.feature_dim, odim=params.encoder_dim)
    elif params.subsampling_factor == 4:
        return Conv2dSubsampling4(idim=params.feature_dim, odim=params.encoder_dim)
    else:
        raise ValueError(f"Unsupported subsampling_factor: {params.subsampling_factor}")


def get_encoder_model(params) -> nn.Module:
    return LlamaAudioEncoder(
        encoder_dim=params.encoder_dim,
        num_layers=params.num_layers,
        num_attention_heads=params.num_heads,
        hidden_act="gelu",
        use_flash_attention=params.use_flash_attention,
        attention_dropout=params.attention_dropout,
        is_causal=params.causal,
    )


class CausalAudioEncoder(nn.Module):
    def __init__(self, config, num_mels: int = 128):
        super().__init__()
        self.encoder_embed = get_encoder_embed(config)
        self.encoder = get_encoder_model(config)

    def forward_encoder(
        self, x: torch.Tensor, x_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert torch.all(x_lens > 0)
        x, x_lens = self.encoder_embed(x, x_lens)
        output = self.encoder(x, x_lens)
        return output.last_hidden_state, x_lens


import random
import contextlib
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn.utils import rnn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers.cache_utils import Cache, StaticCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import LlamaPreTrainedModel, GenerationMixin, LlamaModel
try:
    from liger_kernel.transformers import LigerCrossEntropyLoss
except:
    LigerCrossEntropyLoss = None
    print("failed to load LigerCrossEntropyLoss")


def _prepare_4d_causal_attention_mask_with_cache_position(
    attention_mask: torch.Tensor,
    sequence_length: int,
    target_length: int,
    dtype: torch.dtype,
    device: torch.device,
    min_dtype: float,
    cache_position: torch.Tensor,
    batch_size: int,
):
    """
    Creates a causal 4D mask of shape `(batch_size, 1, query_length, key_value_length)` from a 2D mask of shape
    `(batch_size, key_value_length)`, or if the input `attention_mask` is already 4D, do nothing.

    Args:
        attention_mask (`torch.Tensor`):
            A 2D attention mask of shape `(batch_size, key_value_length)` or a 4D attention mask of shape `(batch_size, 1, query_length, key_value_length)`.
        sequence_length (`int`):
            The sequence length being processed.
        target_length (`int`):
            The target length: when generating with static cache, the mask should be as long as the static cache, to account for the 0 padding, the part of the cache that is not filled yet.
        dtype (`torch.dtype`):
            The dtype to use for the 4D attention mask.
        device (`torch.device`):
            The device to plcae the 4D attention mask on.
        min_dtype (`float`):
            The minimum value representable with the dtype `dtype`.
        cache_position (`torch.Tensor`):
            Indices depicting the position of the input sequence tokens in the sequence.
        batch_size (`torch.Tensor`):
            Batch size.
    """
    if attention_mask is not None and attention_mask.dim() == 4:
        # In this case we assume that the mask comes already in inverted form and requires no inversion or slicing.
        causal_mask = attention_mask
    else:
        causal_mask = torch.full((sequence_length, target_length), fill_value=min_dtype, dtype=dtype, device=device)
        if sequence_length != 1:
            causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask *= torch.arange(target_length, device=device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(batch_size, 1, -1, -1)
        if attention_mask is not None:
            causal_mask = causal_mask.clone()  # copy to contiguous memory for in-place edit
            mask_length = attention_mask.shape[-1]
            padding_mask = causal_mask[:, :, :, :mask_length] + attention_mask[:, None, None, :]
            padding_mask = padding_mask == 0
            causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
                padding_mask, min_dtype
            )

    return causal_mask


class HalfFreezeEmbedding(nn.Module):
    def __init__(self, original_embedding, additional_embedding_num):
        super(HalfFreezeEmbedding, self).__init__()

        self.original_embedding = nn.Embedding.from_pretrained(original_embedding, freeze=True)
        self.orgemb_num = self.original_embedding.weight.size(0)
        self.embedding_dim = original_embedding.size(1)
        self.additional_embedding = nn.Parameter(torch.randn(additional_embedding_num, original_embedding.size(1), dtype=torch.float32), requires_grad=True)

    def forward(self, indices):
        original_mask = indices < self.original_embedding.num_embeddings
        original_indices = indices[original_mask]
        original_result = self.original_embedding(original_indices)

        additional_mask = ~original_mask
        additional_indices = indices[additional_mask] - self.orgemb_num
        additional_result = self.additional_embedding[additional_indices].to(original_result.dtype)

        result = torch.zeros(*indices.shape, self.embedding_dim, dtype=original_result.dtype).to(original_mask.device)
        result[original_mask] = original_result
        result[additional_mask] = additional_result

        return result


class HalfFreezeLinear(nn.Module):
    def __init__(self, original_linear, new_dim):
        super(HalfFreezeLinear, self).__init__()
        self.original_linear = original_linear
        self.new_linear = nn.Linear(original_linear.in_features, new_dim, bias=False)
        for param in self.original_linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        x1 = self.original_linear(x)
        x2 = self.new_linear(x)
        y = torch.cat([x1, x2], dim=-1)
        return y


class LatentHead(nn.Module):
    """Three-layer two-headed MLP predicting mean and log-variance of next
    latent embedding (CoLaR Appendix A).

    Default architecture uses a shared 3-layer MLP trunk with SiLU activations
    and a single RMSNorm on the output, then two separate linear projections
    for mean (μ) and log-variance (log σ²).
    When `independent_mlps=True`, mean/logvar use two separate 3-layer MLP
    trunks (same shape), which reduces gradient interference between branches.

    When `output_size` is specified (e.g. hidden_size // n for latent accumulate
    mode), the first trunk layer projects from hidden_size down to output_size,
    and all subsequent layers and heads operate at output_size.
    """

    def __init__(self, hidden_size, output_size=None, independent_mlps=False):
        super().__init__()
        self.independent_mlps = independent_mlps
        out = output_size if output_size is not None else hidden_size

        def _build_trunk():
            return nn.Sequential(
                nn.Linear(hidden_size, out, bias=False),
                nn.SiLU(),
                nn.Linear(out, out, bias=False),
                nn.SiLU(),
                nn.Linear(out, out, bias=False),
                nn.RMSNorm(out),
            )

        if self.independent_mlps:
            self.mean_trunk = _build_trunk()
            self.logvar_trunk = _build_trunk()
        else:
            self.trunk = _build_trunk()

        self.mean_head = nn.Linear(out, out, bias=False)
        self.logvar_head = nn.Linear(out, out, bias=False)

    def forward(self, hidden_states):
        if self.independent_mlps:
            mean_h = self.mean_trunk(hidden_states)
            logvar_h = self.logvar_trunk(hidden_states)
            return self.mean_head(mean_h), self.logvar_head(logvar_h)

        h = self.trunk(hidden_states)
        return self.mean_head(h), self.logvar_head(h)


class EDLLatentHead(nn.Module):
    """Four-headed MLP predicting NIG hyper-parameters (γ, υ, α, β) per dimension.

    Implements the evidential deep learning approach from DEER
    (Wu et al., ACL 2023) adapted for latent embedding prediction.

    When `output_size` is specified, a shared projection layer first maps from
    hidden_size to output_size, and the four heads operate at output_size.
    """

    def __init__(self, hidden_size, output_size=None):
        super().__init__()
        out = output_size if output_size is not None else hidden_size
        self.proj = nn.Linear(hidden_size, out, bias=False) if out != hidden_size else nn.Identity()
        self.gamma_head = nn.Linear(out, out, bias=False)    # mean (γ ∈ R)
        self.upsilon_head = nn.Linear(out, out, bias=False)  # precision (υ > 0)
        self.alpha_head = nn.Linear(out, out, bias=False)    # shape (α > 1)
        self.beta_head = nn.Linear(out, out, bias=False)     # scale (β > 0)

    def forward(self, hidden_states):
        h = self.proj(hidden_states)
        gamma = self.gamma_head(h)
        upsilon = F.softplus(self.upsilon_head(h))
        alpha = F.softplus(self.alpha_head(h)) + 1.0  # ensure α > 1
        beta = F.softplus(self.beta_head(h))
        return gamma, upsilon, alpha, beta


class DirichletLatentHead(nn.Module):
    """Predict token-mixture uncertainty for latent embedding generation.

    The head emits:
      - concentration `c > 0` for a sparse Dirichlet over a candidate token set
      - temperature `tau > 0` for shaping the LM-head token mean distribution
      - optional scale `rho > 0` when latent targets use sum/sqrt(k) aggregation
    """

    def __init__(self, hidden_size, use_scale=False):
        super().__init__()
        self.use_scale = use_scale
        self.trunk = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.RMSNorm(hidden_size),
        )
        self.conc_head = nn.Linear(hidden_size, 1, bias=False)
        self.temp_head = nn.Linear(hidden_size, 1, bias=False)
        self.scale_head = nn.Linear(hidden_size, 1, bias=False) if use_scale else None

    def forward(self, hidden_states):
        h = self.trunk(hidden_states)
        concentration = F.softplus(self.conc_head(h)) + 1e-4
        temperature = F.softplus(self.temp_head(h)) + 1e-4
        scale = None
        if self.scale_head is not None:
            scale = F.softplus(self.scale_head(h)) + 1e-4
        return concentration, temperature, scale


class _CausalTransformerBlock(nn.Module):
    """Single Transformer block with causal (upper-triangular) self-attention.

    Supports an optional KV cache for efficient incremental decoding.
    When *past_kv* is provided, only the new query tokens attend to the full
    (cached + new) key/value sequence, and the updated cache is returned.
    """

    def __init__(self, hidden_size, num_heads, ff_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, hidden_size),
        )

    def forward(self, x, past_kv=None, use_cache=False):
        """
        Args:
            x: (batch, seq_len, hidden_size) — new tokens only when using cache.
            past_kv: optional tuple (cached_key, cached_value), each
                     (batch, past_len, hidden_size).
            use_cache: if True, return the updated (key, value) cache.

        Returns:
            x: (batch, seq_len, hidden_size)
            new_kv: tuple (key, value) if use_cache else None
        """
        h = self.norm1(x)

        if past_kv is not None:
            # Concatenate cached keys/values with new ones for full context
            cached_k, cached_v = past_kv
            k = torch.cat([cached_k, h], dim=1)
            v = torch.cat([cached_v, h], dim=1)
        else:
            k = h
            v = h

        new_kv = (k, v) if use_cache else None

        # Build causal mask: query tokens can only attend to past + current
        q_len = h.size(1)
        kv_len = k.size(1)
        # (q_len, kv_len) — True means *masked out*
        causal_mask = torch.triu(
            torch.ones(q_len, kv_len, device=x.device, dtype=torch.bool),
            diagonal=kv_len - q_len + 1,
        )

        attn_out, _ = self.attn(h, k, v, attn_mask=causal_mask, is_causal=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


class DuplexHead(nn.Module):
    """Binary classifier predicting listen (0) vs speak (1) from hidden states.

    When *use_transformer* is False (default), this is a single linear layer
    (the original behaviour).  When True, hidden states first pass through a
    lightweight 2-layer causal Transformer before the final linear classifier.

    The transformer variant supports KV caching via *past_key_values* /
    *use_cache* so that during streaming inference only the newest hidden
    state needs to be fed while the full history is kept in the cache.
    """

    TRANSFORMER_DIM = 1024

    def __init__(self, hidden_size, use_transformer=False, num_heads=8, ff_dim=None):
        super().__init__()
        self.use_transformer = use_transformer
        self.num_layers = 2

        if use_transformer:
            d = self.TRANSFORMER_DIM
            if ff_dim is None:
                ff_dim = d * 4
            self.proj_in = nn.Linear(hidden_size, d)
            self.transformer = nn.ModuleList([
                _CausalTransformerBlock(d, num_heads, ff_dim)
                for _ in range(self.num_layers)
            ])
            self.norm = nn.LayerNorm(d)
            self.classifier = nn.Linear(d, 2, bias=False)
        else:
            self.classifier = nn.Linear(hidden_size, 2, bias=False)

    def forward(self, hidden_states, past_key_values=None, use_cache=False):
        """
        Args:
            hidden_states: (batch, seq_len, hidden) or (seq_len, hidden).
            past_key_values: list of (key, value) tuples, one per layer.
                             None when not using cache or on the first call.
            use_cache: if True, return updated past_key_values.

        Returns:
            logits: (*, 2)
            new_past_key_values: list of (key, value) tuples if use_cache,
                                 else None.
        """
        if self.use_transformer:
            needs_squeeze = False
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(0)
                needs_squeeze = True

            hidden_states = self.proj_in(hidden_states)

            new_past_key_values = []
            for i, layer in enumerate(self.transformer):
                past_kv = past_key_values[i] if past_key_values is not None else None
                hidden_states, new_kv = layer(
                    hidden_states, past_kv=past_kv, use_cache=use_cache
                )
                if use_cache:
                    new_past_key_values.append(new_kv)

            hidden_states = self.norm(hidden_states)

            if needs_squeeze:
                hidden_states = hidden_states.squeeze(0)

            logits = self.classifier(hidden_states)
            return (logits, new_past_key_values) if use_cache else logits

        return self.classifier(hidden_states)


class ReasonLevelHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
            nn.RMSNorm(hidden_size),
        )
        self.classifier = nn.Linear(hidden_size, 2, bias=False)

    def forward(self, hidden_states):
        return self.classifier(self.trunk(hidden_states))


class Llama_SALMONN_omni(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model
    
    def add_learnable_embeddings(self, emb_num):
        new_embed_tokens = HalfFreezeEmbedding(self.model.embed_tokens.weight, emb_num)
        new_lm_head = HalfFreezeLinear(self.lm_head, emb_num)
        self.model.embed_tokens = new_embed_tokens
        self.lm_head = new_lm_head
        self.vocab_size += emb_num
        self.config.vocab_size += emb_num

    def maybe_autocast(self, dtype=torch.bfloat16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.amp.autocast(device_type="cuda",dtype=dtype)
        else:
            return contextlib.nullcontext()
        
    def encode_speech(self, env_fbank_feature, env_fbank_feature_len, assist_fbank_feature, assist_fbank_feature_len, n_speech_tokens):
        if (self.lazy_encode and self.need_encode) or not self.lazy_encode:
            if self.add_assist_stream and not self.simple_mode:
                env_fbank_feature = torch.cat((env_fbank_feature, assist_fbank_feature), dim=0)
                env_fbank_feature_len = torch.cat((env_fbank_feature_len, assist_fbank_feature_len), dim=0)

            if self.speech_encoder_type == "mamba":
                with self.maybe_autocast():
                    speech_embeds, encoder_out_lens, spkr_embedding = self.speech_encoder.get_embeddings(
                        env_fbank_feature,
                        env_fbank_feature_len,
                        extract_spkr_embed=False
                    )
            elif self.speech_encoder_type == "transformer_v2":
                with self.maybe_autocast():
                    speech_embeds, encoder_out_lens = self.speech_encoder.forward_encoder(
                        env_fbank_feature,
                        env_fbank_feature_len,
                    )

            with self.maybe_autocast(self.autocast_dtype):
                speech_embeds = self.ln_speech(speech_embeds)
                bsz, seqlen, ndim = speech_embeds.size()
                if seqlen % int(self.speech_enc_llm_proj_setting[0]) != 0:
                    pad_embeds = torch.zeros(
                        (bsz, (seqlen // int(self.speech_enc_llm_proj_setting[0]) + 1) * int(self.speech_enc_llm_proj_setting[0]) - seqlen, ndim), dtype=speech_embeds.dtype, device=speech_embeds.device
                    )
                    speech_embeds = torch.cat((speech_embeds, pad_embeds), dim=1)

                    bsz, seqlen, ndim = speech_embeds.size()
                speech_embeds = speech_embeds.view(bsz, seqlen // int(self.speech_enc_llm_proj_setting[0]), ndim * int(self.speech_enc_llm_proj_setting[0]))
                speech_embeds = self.speech_enc_llm_proj(speech_embeds)

                if self.add_assist_stream and not self.simple_mode:
                    bsz, seqlen, ndim = speech_embeds.size()
                    env_speech_embeds, assist_speech_embeds = speech_embeds.chunk(2, dim=0)
                    speech_embeds = torch.cat(
                        [env_speech_embeds.unsqueeze(2), assist_speech_embeds.unsqueeze(2)], dim=2
                    ).view(bsz // 2, 2 * seqlen, ndim)

            if self.lazy_encode:
                self.need_encode = False
                self.last_speech_embeds = speech_embeds.clone()

        if self.lazy_encode:
            speech_embeds = self.last_speech_embeds

        ret_embeds = []
        for i in range(len(n_speech_tokens)):
            ret_embeds.append(speech_embeds[i, :n_speech_tokens[i]])
        speech_embeds = torch.cat(ret_embeds, dim=0)

        return speech_embeds
    
    def prepare_inputs_embeds(self, input_ids, env_fbank_feature, env_fbank_feature_len, assist_fbank_feature, assist_fbank_feature_len, n_speech_tokens):
        latent_embed_token_id = getattr(self, 'latent_embed_token_id', None)
        tmp_input_ids = input_ids.clone()
        if latent_embed_token_id is not None and not getattr(self, "latent_embed_in_vocab", False):
            tmp_input_ids[tmp_input_ids == latent_embed_token_id] = self.audio_pad_token_id
        inputs_embeds = self.model.model.embed_tokens(tmp_input_ids) if self.backbone_setting[0] == "lora" else self.model.embed_tokens(tmp_input_ids)

        if env_fbank_feature is not None and any(n_speech_tokens):
            speech_embeds = self.encode_speech(env_fbank_feature, env_fbank_feature_len, assist_fbank_feature, assist_fbank_feature_len, n_speech_tokens).to(inputs_embeds.dtype)

            mask = input_ids == self.audio_pad_token_id
            mask_unsqueezed = mask.unsqueeze(-1)
            mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
            speech_mask = mask_expanded.to(inputs_embeds.device)
            inputs_embeds = inputs_embeds.masked_scatter(speech_mask, speech_embeds)

        # Inference-time latent reasoning: replace token embeddings with
        # previously predicted latent embeddings.
        latent_accumulate = (
            getattr(self, 'latent_accumulate', False)
            and not getattr(self, "latent_accumulate_interleave", False)
        )
        if latent_accumulate:
            # Accumulate mode: either replace <|latent_embed|> tokens with
            # concatenated latent embeddings or add them onto previously
            # recorded positions in the sequence.
            accum_embeds = getattr(self, '_latent_accum_full_embeds', None)
            add_to_existing_input = (
                getattr(self, "latent_accumulate_add_to_last_input", False)
                or getattr(self, "latent_accumulate_add_to_next_input", False)
            )
            latent_embed_token_id = getattr(self, 'latent_embed_token_id', None)
            if accum_embeds is not None and len(accum_embeds) > 0 and input_ids is not None:
                if add_to_existing_input:
                    accum_positions = getattr(self, "_latent_accum_add_positions", None)
                    if accum_positions is not None:
                        if torch.is_tensor(accum_positions):
                            if accum_positions.dim() == 1:
                                accum_positions = [accum_positions.tolist()]
                            else:
                                accum_positions = [row.tolist() for row in accum_positions]
                        elif isinstance(accum_positions, (list, tuple)):
                            if len(accum_positions) == 0:
                                accum_positions = []
                            elif isinstance(accum_positions[0], (list, tuple)):
                                accum_positions = [list(pos) for pos in accum_positions]
                            elif torch.is_tensor(accum_positions[0]):
                                accum_positions = [pos.tolist() for pos in accum_positions]
                            else:
                                accum_positions = [list(accum_positions)]
                        else:
                            accum_positions = []

                        for b in range(input_ids.shape[0]):
                            batch_positions = accum_positions[b] if b < len(accum_positions) else []
                            n_replace = min(len(accum_embeds), len(batch_positions))
                            for i in range(n_replace):
                                pos = int(batch_positions[i])
                                if 0 <= pos < inputs_embeds.shape[1]:
                                    inputs_embeds[b, pos] = inputs_embeds[b, pos] + accum_embeds[i].to(inputs_embeds.dtype)
                elif latent_embed_token_id is not None:
                    embed_mask = (input_ids == latent_embed_token_id)
                    for b in range(input_ids.shape[0]):
                        embed_positions = embed_mask[b].nonzero(as_tuple=True)[0]
                        n_replace = min(len(accum_embeds), embed_positions.shape[0])
                        for i in range(n_replace):
                            inputs_embeds[b, embed_positions[i]] = accum_embeds[i].to(inputs_embeds.dtype)
        else:
            # Standard mode: replace <|think|> embeddings with predicted latent embeddings.
            latent_embeds = getattr(self, '_latent_inference_embeds', None)
            if latent_embeds is not None and len(latent_embeds) > 0 and input_ids is not None:
                if getattr(self, "latent_accumulate_interleave", False) and latent_embed_token_id is not None:
                    think_mask = (input_ids == latent_embed_token_id)
                else:
                    if not hasattr(self, "think_token_id"):
                        return inputs_embeds
                    think_mask = (input_ids == self.think_token_id)
                for b in range(input_ids.shape[0]):
                    think_positions = think_mask[b].nonzero(as_tuple=True)[0]
                    start_idx = 0
                    if (
                        getattr(self, "latent_accumulate_interleave", False)
                        and getattr(self, "use_init_latent_embed", False)
                        and think_positions.shape[0] > 0
                    ):
                        # The first interleave latent token is the fixed
                        # initial anchor and should keep its token embedding.
                        start_idx = 1
                    n_replace = min(len(latent_embeds), max(think_positions.shape[0] - start_idx, 0))
                    for i in range(n_replace):
                        inputs_embeds[b, think_positions[start_idx + i]] = latent_embeds[i].to(inputs_embeds.dtype)

        return inputs_embeds

    def _compute_lm_head_logits(self, hidden_states):
        if self.config.pretraining_tp > 1 and hasattr(self.lm_head, "weight"):
            lm_head_slices = self.lm_head.weight.split(
                self.vocab_size // self.config.pretraining_tp, dim=0
            )
            logits = [
                F.linear(hidden_states, lm_head_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        return logits.float()

    def _has_any_latent_head(self):
        return (
            hasattr(self, "latent_head")
            or hasattr(self, "edl_latent_head")
            or hasattr(self, "dirichlet_latent_head")
        )

    def _latent_embed_tokens(self):
        return self.model.model.embed_tokens if self.backbone_setting[0] == "lora" else self.model.embed_tokens

    def _lm_head_dtype(self):
        return next(self.lm_head.parameters()).dtype

    def _aggregate_token_support(self, token_ids, weights):
        if token_ids.numel() == 0:
            return token_ids, weights

        weights = weights.to(torch.float32)
        keep = weights > 0
        token_ids = token_ids[keep]
        weights = weights[keep]
        if token_ids.numel() == 0:
            return token_ids, weights

        unique_ids, inverse = torch.unique(token_ids, sorted=True, return_inverse=True)
        agg_weights = torch.zeros(
            unique_ids.shape[0], device=weights.device, dtype=weights.dtype
        )
        agg_weights.scatter_add_(0, inverse, weights)
        return unique_ids, agg_weights

    def _build_latent_target_supports(self, reason_ids, n_latent, pad_token_id):
        """Return token-support ids/counts aligned with `_build_latent_targets`."""
        import math as _math

        device = reason_ids.device
        if n_latent <= 0:
            return [], []

        if reason_ids.numel() == 0:
            pad_ids = torch.tensor([pad_token_id], device=device, dtype=reason_ids.dtype)
            pad_counts = torch.tensor([1.0], device=device, dtype=torch.float32)
            return [pad_ids.clone() for _ in range(n_latent)], [pad_counts.clone() for _ in range(n_latent)]

        supports_ids = []
        supports_counts = []

        if getattr(self, "latent_target_interpolate", False):
            R = reason_ids.shape[0]
            use_actual_counts = getattr(
                self, "latent_target_interpolate_actual_count", False
            )
            if R == 1:
                counts = torch.tensor([1.0], device=device, dtype=torch.float32)
                return [reason_ids[:1].clone() for _ in range(n_latent)], [counts.clone() for _ in range(n_latent)]

            if n_latent == 1:
                if use_actual_counts:
                    weights = torch.ones(R, device=device, dtype=torch.float32)
                else:
                    weights = torch.full((R,), 1.0 / R, device=device, dtype=torch.float32)
                ids, counts = self._aggregate_token_support(reason_ids, weights)
                return [ids], [counts]

            if R > n_latent:
                if use_actual_counts:
                    for i in range(n_latent):
                        start = int(_math.floor(i * R / n_latent))
                        end = int(_math.ceil((i + 1) * R / n_latent))
                        end = max(end, start + 1)
                        group = reason_ids[start:end]
                        weights = torch.ones(
                            group.shape[0], device=device, dtype=torch.float32
                        )
                        ids, counts = self._aggregate_token_support(group, weights)
                        supports_ids.append(ids)
                        supports_counts.append(counts)
                else:
                    # Reuse adaptive pooling on an identity basis so the support
                    # weights match the embedding interpolation exactly.
                    basis = torch.eye(R, device=device, dtype=torch.float32).unsqueeze(0)
                    contrib = F.adaptive_avg_pool1d(basis, n_latent).squeeze(0).transpose(0, 1)
                    for row in contrib:
                        ids, counts = self._aggregate_token_support(reason_ids, row)
                        supports_ids.append(ids)
                        supports_counts.append(counts)
                return supports_ids, supports_counts

            src_pos = torch.linspace(
                0, R - 1, steps=n_latent, device=device, dtype=torch.float32
            )
            left = torch.floor(src_pos).long()
            right = torch.clamp(left + 1, max=R - 1)
            alpha = src_pos - left.to(src_pos.dtype)
            for i in range(n_latent):
                if use_actual_counts:
                    pos = torch.unique(
                        torch.stack((left[i], right[i])), sorted=True
                    )
                    ids, counts = self._aggregate_token_support(
                        reason_ids[pos],
                        torch.ones(pos.shape[0], device=device, dtype=torch.float32),
                    )
                else:
                    weights = torch.zeros(R, device=device, dtype=torch.float32)
                    weights[left[i]] += 1.0 - alpha[i]
                    weights[right[i]] += alpha[i]
                    ids, counts = self._aggregate_token_support(reason_ids, weights)
                supports_ids.append(ids)
                supports_counts.append(counts)
            return supports_ids, supports_counts

        R = reason_ids.shape[0]
        token_groups = []
        if R > n_latent:
            c = _math.ceil(R / n_latent)
            for i in range(0, R, c):
                token_groups.append(reason_ids[i : i + c])
        else:
            for i in range(R):
                token_groups.append(reason_ids[i : i + 1])

        if len(token_groups) < n_latent:
            pad_group = torch.tensor([pad_token_id], device=device, dtype=reason_ids.dtype)
            token_groups = [pad_group for _ in range(n_latent - len(token_groups))] + token_groups
        elif len(token_groups) > n_latent:
            token_groups = token_groups[:n_latent]

        for group in token_groups:
            weights = torch.ones(group.shape[0], device=device, dtype=torch.float32)
            ids, counts = self._aggregate_token_support(group, weights)
            supports_ids.append(ids)
            supports_counts.append(counts)

        return supports_ids, supports_counts

    def _predict_dirichlet_latent(
        self,
        hidden,
        target_token_ids=None,
        target_token_counts=None,
        sample=False,
        include_target_tokens_in_candidates=True,
        return_full_logits=False,
    ):
        """Predict mean/sample latent embeddings from a sparse Dirichlet token mixture."""
        head_dtype = self.dirichlet_latent_head.conc_head.weight.dtype
        hidden = hidden.to(head_dtype)
        concentration, temperature, scale = self.dirichlet_latent_head(hidden)
        concentration = concentration.float().view(-1)[0]
        temperature = temperature.float().view(-1)[0]
        scale = scale.float().view(-1)[0] if scale is not None else None

        lm_dtype = self._lm_head_dtype()
        logits = self._compute_lm_head_logits(hidden.to(lm_dtype)).float().view(-1)

        topk = max(int(getattr(self, "latent_dirichlet_topk", 64)), 1)
        topk = min(topk, logits.shape[0])
        candidate_ids = torch.topk(logits, k=topk, dim=-1).indices
        if (
            include_target_tokens_in_candidates
            and target_token_ids is not None
            and target_token_ids.numel() > 0
        ):
            candidate_ids = torch.unique(
                torch.cat([candidate_ids, target_token_ids.to(candidate_ids.device)]),
                sorted=True,
            )

        candidate_logits = logits[candidate_ids]
        q = F.softmax(candidate_logits / temperature.clamp(min=1e-4), dim=-1)
        alpha = concentration * q + float(getattr(self, "latent_dirichlet_alpha_eps", 1e-4))

        embed_fn = self._latent_embed_tokens()
        with torch.no_grad():
            candidate_embeds = embed_fn(candidate_ids).float()

        pred_scale = q.new_tensor(1.0)
        if scale is not None:
            pred_scale = scale

        mean_embed = torch.matmul(q, candidate_embeds) * pred_scale

        sample_embed = None
        if sample:
            sampled_probs = torch.distributions.Dirichlet(alpha).rsample()
            sample_embed = torch.matmul(sampled_probs, candidate_embeds) * pred_scale

        aligned_counts = None
        if target_token_ids is not None and target_token_counts is not None:
            target_token_ids = target_token_ids.to(candidate_ids.device)
            target_token_counts = target_token_counts.to(q.dtype)
            match = candidate_ids.unsqueeze(-1) == target_token_ids.unsqueeze(0)
            aligned_counts = match.to(q.dtype) @ target_token_counts

        return {
            "mean_embed": mean_embed,
            "sample_embed": sample_embed,
            "alpha": alpha,
            "candidate_ids": candidate_ids,
            "aligned_counts": aligned_counts,
            "pred_scale": pred_scale,
            "full_logits": logits if return_full_logits else None,
        }

    def _compute_dirichlet_cover_loss(self, logits, target_token_ids):
        """Encourage the full LM distribution to place mass on target support tokens."""
        if logits is None or target_token_ids is None or target_token_ids.numel() == 0:
            device = (
                target_token_ids.device
                if torch.is_tensor(target_token_ids)
                else next(self.parameters()).device
            )
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        logits = logits.float().view(-1)
        target_token_ids = torch.unique(target_token_ids.to(logits.device))
        support_logits = logits[target_token_ids]
        log_support_mass = torch.logsumexp(support_logits, dim=0) - torch.logsumexp(logits, dim=0)
        return -log_support_mass

    def _compute_dirichlet_position_loss(
        self,
        hidden,
        target_embed,
        support_ids,
        support_counts,
        sigma=None,
    ):
        """Compute one Dirichlet latent loss term for a single latent position."""
        embed_w = float(getattr(self, "latent_dirichlet_embed_loss_weight", 1.0))
        dm_w = float(getattr(self, "latent_dirichlet_dm_loss_weight", 0.25))
        cover_w = float(getattr(self, "latent_dirichlet_cover_loss_weight", 0.25))
        scale_w = float(getattr(self, "latent_dirichlet_scale_loss_weight", 0.01))
        loss_variant = str(
            getattr(self, "latent_dirichlet_loss_variant", "legacy") or "legacy"
        ).lower()
        use_topk_cover = loss_variant == "topk_cover"

        pred = self._predict_dirichlet_latent(
            hidden,
            target_token_ids=support_ids,
            target_token_counts=support_counts,
            sample=False,
            include_target_tokens_in_candidates=not use_topk_cover,
            return_full_logits=use_topk_cover,
        )
        mean_embed = pred["mean_embed"]
        if sigma is not None:
            mean_embed = mean_embed / sigma
        embed_loss = (mean_embed - target_embed).pow(2).mean()

        aligned_counts = pred["aligned_counts"]
        alpha = pred["alpha"]
        count_sum = aligned_counts.sum()
        dm_log_prob = (
            torch.lgamma(alpha.sum())
            - torch.lgamma(alpha.sum() + count_sum)
            + torch.lgamma(alpha + aligned_counts).sum()
            - torch.lgamma(alpha).sum()
        )
        total_pos_loss = embed_w * embed_loss - dm_w * dm_log_prob

        if use_topk_cover:
            cover_loss = self._compute_dirichlet_cover_loss(
                pred["full_logits"], support_ids
            )
            total_pos_loss = total_pos_loss + cover_w * cover_loss

        if getattr(self, "latent_dirichlet_use_scale", False):
            target_scale = support_counts.sum().sqrt()
            pred_scale = pred["pred_scale"].clamp(min=1e-6)
            scale_loss = (
                torch.log(pred_scale) - torch.log(target_scale.clamp(min=1e-6))
            ).pow(2)
            total_pos_loss = total_pos_loss + scale_w * scale_loss

        return total_pos_loss

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        input_type_ids: Optional[torch.LongTensor] = None,
        loss_weights: Optional[torch.FloatTensor] = None,
        env_fbank_feature: Optional[torch.FloatTensor] = None,
        env_fbank_feature_len: Optional[torch.LongTensor] = None,
        assist_fbank_feature: Optional[torch.FloatTensor] = None,
        assist_fbank_feature_len: Optional[torch.LongTensor] = None,
        n_speech_tokens = None,
        tts_features = None,
        sent_lens = None,
        latent_reason_ids: Optional[torch.LongTensor] = None,
        latent_reason_len: Optional[torch.LongTensor] = None,
        latent_mask: Optional[torch.FloatTensor] = None,
        duplex_labels: Optional[torch.LongTensor] = None,
        reason_level_labels: Optional[torch.LongTensor] = None,
        reason_level_positions: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        need_latent_intermediate = (
            self._has_any_latent_head()
            and int(getattr(self, "latent_head_layer", -1)) != -1
        )
        output_hidden_states = (
            (output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states)
            or self.speech_synthesizer_type != "none"
            or need_latent_intermediate
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        model_return_dict = return_dict or need_latent_intermediate

        inputs_embeds = self.prepare_inputs_embeds(input_ids, env_fbank_feature, env_fbank_feature_len, assist_fbank_feature, assist_fbank_feature_len, n_speech_tokens)

        # Replace supervised latent-token embeddings with compressed reason
        # embeddings and cache the latent targets for post-LLM loss
        # computation.
        latent_targets_cache = None
        latent_positions_cache = None
        latent_pad_mask_cache = None
        latent_target_supports_cache = None
        latent_accum_cache = None
        latent_accumulate = (
            getattr(self, "latent_accumulate", False)
            and not getattr(self, "latent_accumulate_interleave", False)
        )
        if self._has_any_latent_head() and latent_reason_ids is not None and latent_mask is not None:
            if latent_accumulate:
                # Accumulate mode: keep <|think|>, replace <|latent_embed|>
                inputs_embeds, latent_accum_cache = self._prepare_latent_accumulate_inputs(
                    inputs_embeds, latent_reason_ids, latent_reason_len, latent_mask
                )
            else:
                (
                    inputs_embeds,
                    latent_targets_cache,
                    latent_positions_cache,
                    latent_pad_mask_cache,
                    latent_target_supports_cache,
                ) = self._prepare_latent_inputs(
                    inputs_embeds, latent_reason_ids, latent_reason_len, latent_mask
                )

                # Scheduled sampling (Bengio et al., 2015): occasionally replace
                # ground-truth think embeddings with the model's own predictions
                # so that training mirrors the imperfect inputs seen at inference.
                if self.training and latent_positions_cache is not None:
                    inputs_embeds = self._apply_scheduled_sampling(
                        inputs_embeds, latent_targets_cache, latent_positions_cache,
                        attention_mask, position_ids,
                    )
                    if hasattr(self, "ss_global_step") and torch.is_tensor(self.ss_global_step):
                        self.ss_global_step += 1
                    else:
                        self.ss_global_step = getattr(self, "ss_global_step", 0) + 1

        model = self.model.model if self.backbone_setting[0] == "lora" else self.model
        outputs = model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=model_return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        latent_hidden_states = hidden_states
        latent_layer = int(getattr(self, "latent_head_layer", -1))
        if latent_layer != -1:
            if not hasattr(outputs, "hidden_states") or outputs.hidden_states is None:
                raise RuntimeError("latent_head_layer != -1 requires output_hidden_states=True")
            latent_hidden_states = outputs.hidden_states[latent_layer]
        logits = self._compute_lm_head_logits(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            if loss_weights is not None:
                shift_loss_weights = loss_weights[..., 1:].contiguous().view(-1)
                loss_fct = LigerCrossEntropyLoss(reduction="none") if LigerCrossEntropyLoss is not None else CrossEntropyLoss(reduction="none")
            else:
                loss_fct = LigerCrossEntropyLoss() if LigerCrossEntropyLoss is not None else CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
            if loss_weights is not None:
                loss = (loss * shift_loss_weights).sum() / (shift_labels != -100).sum()

        latent_loss = None
        latent_lm_ce_loss = None
        if latent_accumulate and latent_accum_cache is not None:
            latent_loss_weight = float(getattr(self, "latent_loss_weight", 1.0))
            if latent_loss_weight != 0.0:
                latent_loss = self._compute_latent_accumulate_loss(
                    latent_hidden_states, latent_accum_cache
                )
            if getattr(self, "latent_accumulate_lm_ce_loss", False):
                latent_lm_ce_loss = self._compute_latent_accumulate_lm_ce_loss(
                    latent_hidden_states, latent_accum_cache
                )
        elif hasattr(self, "dirichlet_latent_head") and latent_targets_cache is not None:
            latent_loss = self._compute_dirichlet_latent_loss(
                latent_hidden_states,
                latent_targets_cache,
                latent_positions_cache,
                latent_target_supports_cache,
                latent_pad_mask_cache,
            )
        elif hasattr(self, 'edl_latent_head') and latent_targets_cache is not None:
            latent_loss = self._compute_edl_latent_loss(
                latent_hidden_states, latent_targets_cache, latent_positions_cache, latent_pad_mask_cache
            )
        elif hasattr(self, 'latent_head') and latent_targets_cache is not None:
            latent_loss = self._compute_latent_loss(
                latent_hidden_states, latent_targets_cache, latent_positions_cache, latent_pad_mask_cache
            )

        if latent_loss is not None:
            if loss is not None:
                loss = loss + self.latent_loss_weight * latent_loss
            else:
                loss = self.latent_loss_weight * latent_loss
        if latent_lm_ce_loss is not None:
            if loss is not None:
                loss = loss + self.latent_accumulate_lm_ce_loss_weight * latent_lm_ce_loss
            else:
                loss = self.latent_accumulate_lm_ce_loss_weight * latent_lm_ce_loss

        duplex_loss = None
        if hasattr(self, 'duplex_head') and duplex_labels is not None:
            duplex_loss = self._compute_duplex_loss(hidden_states, duplex_labels)
            if loss is not None:
                loss = loss + self.duplex_loss_weight * duplex_loss
            else:
                loss = self.duplex_loss_weight * duplex_loss

        reason_level_loss = None
        if (
            hasattr(self, 'reason_level_head')
            and reason_level_labels is not None
            and reason_level_positions is not None
        ):
            reason_level_loss = self._compute_reason_level_loss(
                hidden_states, reason_level_positions, reason_level_labels
            )
            reason_level_loss_weight = float(getattr(self, "reason_level_loss_weight", 0.0))
            if loss is not None:
                loss = loss + reason_level_loss_weight * reason_level_loss
            else:
                loss = reason_level_loss_weight * reason_level_loss

        if self.speech_synthesizer_type == "cosy" and sent_lens is not None:
            text_tokens, text_token_lens, speech_tokens, speech_token_lens = [], [], [], []
            for i in range(len(sent_lens)):
                if len(sent_lens[i]) > 0:
                    tts_mask = input_type_ids[i] == 1
                    tts_embeds = torch.split(
                        outputs.hidden_states[self.embed_layer_idx][i][tts_mask], sent_lens[i]
                    )
                    for j in range(len(sent_lens[i])):
                        text_tokens.append(tts_embeds[j])
                        text_token_lens.append(sent_lens[i][j])
                        speech_tokens.append(tts_features[i][j][0].squeeze(0))
                        speech_token_lens.append(tts_features[i][j][1])

                        if text_token_lens[-1] / self.cosy.llm.text_chunk > speech_token_lens[-1] / self.cosy.llm.audio_chunk:
                            text_tokens = text_tokens[:-1]
                            text_token_lens = text_token_lens[:-1]
                            speech_tokens = speech_tokens[:-1]
                            speech_token_lens = speech_token_lens[:-1]

            if len(text_tokens) > 0:
                used_idx = random.sample(range(len(text_tokens)), min(len(text_tokens), 9))
                text_tokens = [text_tokens[i] for i in used_idx]
                text_token_lens = [text_token_lens[i] for i in used_idx]
                speech_tokens = [speech_tokens[i] for i in used_idx]
                speech_token_lens = [speech_token_lens[i] for i in used_idx]

                text_tokens = rnn.pad_sequence(text_tokens, batch_first=True).to(self.model.device)
                speech_tokens = rnn.pad_sequence(speech_tokens, batch_first=True).to(self.model.device)
                text_token_lens = torch.tensor(text_token_lens).to(self.model.device)
                speech_token_lens = torch.tensor(speech_token_lens).to(self.model.device)

                tts_loss_weight = self.tts_loss_weight
            else:
                text_tokens = outputs.hidden_states[self.embed_layer_idx][0, :20].unsqueeze(0)
                text_token_lens = torch.tensor([text_tokens.shape[1]]).to(text_tokens.device)
                speech_tokens = torch.tensor([[0 for i in range(100)] for j in range(1)]).to(text_tokens.device)
                speech_token_lens = torch.tensor([100]).to(text_tokens.device)

                tts_loss_weight = 0.

            prompt_text_token = [[] for _ in range(len(text_tokens))]

            with self.maybe_autocast(self.autocast_dtype):
                text_tokens = self.llm_syn_proj(text_tokens)
                cosy_outputs = self.cosy.llm(text_tokens, text_token_lens, speech_tokens, speech_token_lens, prompt_text_token=prompt_text_token)

            loss += tts_loss_weight * cosy_outputs["loss"]

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        model_output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        if latent_loss is not None:
            model_output.latent_loss = latent_loss
        if latent_lm_ce_loss is not None:
            model_output.latent_lm_ce_loss = latent_lm_ce_loss
        if duplex_loss is not None:
            model_output.duplex_loss = duplex_loss
        if reason_level_loss is not None:
            model_output.reason_level_loss = reason_level_loss
        return model_output

    def _build_latent_targets(self, reason_ids, n_latent, embed_fn, pad_embed, return_pad_mask=False):
        """Build latent target embeddings from reason token ids.

        Default mode (latent_target_interpolate=False):
          compress when reason is longer, then front-pad with pad_embed when
          reason is shorter.
        Interpolate mode (latent_target_interpolate=True):
          upsample via linear interpolation when reason is shorter; downsample
          via adaptive average pooling when reason is longer so every source
          embedding contributes.

        Returns a tensor of shape (n_latent, hidden_size).
        """
        import math as _math

        with torch.no_grad():
            reason_embeds = embed_fn(reason_ids).float()

        if n_latent <= 0:
            target_embeds = reason_embeds[:0]
            pad_mask = torch.zeros(0, device=reason_embeds.device, dtype=torch.bool)
            if return_pad_mask:
                return target_embeds, pad_mask
            return target_embeds

        if getattr(self, "latent_target_interpolate", False):
            R = reason_embeds.shape[0]
            if R == 0:
                # Defensive fallback; normally filtered by latent_reason_len > 0.
                target_embeds = pad_embed.unsqueeze(0).expand(n_latent, -1)
            elif R == 1:
                target_embeds = reason_embeds.expand(n_latent, -1)
            elif n_latent == 1:
                target_embeds = reason_embeds.mean(dim=0, keepdim=True)
            elif R > n_latent:
                # Downsampling: use adaptive average pooling so every source
                # reason embedding contributes (avoids two-point discard).
                target_embeds = F.adaptive_avg_pool1d(
                    reason_embeds.transpose(0, 1).unsqueeze(0), n_latent
                ).squeeze(0).transpose(0, 1)
            else:
                # Upsampling: linear interpolation on timeline.
                src_pos = torch.linspace(
                    0,
                    R - 1,
                    steps=n_latent,
                    device=reason_embeds.device,
                    dtype=reason_embeds.dtype,
                )
                left = torch.floor(src_pos).long()
                right = torch.clamp(left + 1, max=R - 1)
                alpha = (src_pos - left.to(src_pos.dtype)).unsqueeze(-1)
                target_embeds = (1.0 - alpha) * reason_embeds[left] + alpha * reason_embeds[right]

            # Interpolation mode has no synthetic pad slots.
            pad_mask = torch.zeros(n_latent, device=target_embeds.device, dtype=torch.bool)
            if return_pad_mask:
                return target_embeds, pad_mask
            return target_embeds

        R = reason_embeds.shape[0]
        if R > n_latent:
            c = _math.ceil(R / n_latent)
            compressed = []
            for i in range(0, R, c):
                group = reason_embeds[i : i + c]
                compressed.append(group.sum(dim=0) / _math.sqrt(group.shape[0]))
            target_embeds = torch.stack(compressed)
        else:
            target_embeds = reason_embeds

        pad_mask = torch.zeros(n_latent, device=target_embeds.device, dtype=torch.bool)
        if target_embeds.shape[0] < n_latent:
            pad_len = n_latent - target_embeds.shape[0]
            pad = pad_embed.unsqueeze(0).expand(pad_len, -1)
            target_embeds = torch.cat([pad, target_embeds], dim=0)
            pad_mask[:pad_len] = True
        elif target_embeds.shape[0] > n_latent:
            target_embeds = target_embeds[:n_latent]

        if return_pad_mask:
            return target_embeds, pad_mask
        return target_embeds

    def _update_latent_embed_std(self, target_embeds):
        """Update the running standard deviation of latent target embeddings.

        Uses exponential moving average (momentum=0.99) to track the
        per-element std of compressed embeddings during training.
        At inference the tracked value is used to rescale predicted
        embeddings back to the original LLM embedding distribution
        (CoLaR Appendix A).
        """
        if getattr(self, "latent_target_fixed_std", False):
            return
        if not self.training:
            return
        with torch.no_grad():
            batch_std = target_embeds.std().clamp(min=1e-6)
            momentum = 0.99
            self.latent_embed_std.mul_(momentum).add_(batch_std * (1.0 - momentum))

    def _sample_latent_target_token_ids(self, reason_ids, n_latent, pad_token_id):
        """Sample one source token id for each latent target slot.

        The sampling mirrors the token groups used to build latent targets:
        compressed groups in the default mode, and source-token support sets
        in interpolation mode.
        """
        import math as _math

        if n_latent <= 0:
            return reason_ids[:0]

        device = reason_ids.device
        dtype = reason_ids.dtype

        def _sample_from_group(group_ids):
            if group_ids.numel() == 0:
                return torch.tensor([pad_token_id], device=device, dtype=dtype)
            idx = torch.randint(group_ids.shape[0], (1,), device=device)
            return group_ids[idx]

        if reason_ids.numel() == 0:
            return torch.full((n_latent,), pad_token_id, device=device, dtype=dtype)

        if getattr(self, "latent_target_interpolate", False):
            R = reason_ids.shape[0]
            if R == 1:
                return reason_ids.expand(n_latent).clone()
            if n_latent == 1:
                return _sample_from_group(reason_ids)
            if R > n_latent:
                sampled = []
                for i in range(n_latent):
                    start = int(_math.floor(i * R / n_latent))
                    end = int(_math.ceil((i + 1) * R / n_latent))
                    end = max(end, start + 1)
                    sampled.append(_sample_from_group(reason_ids[start:end]))
                return torch.cat(sampled, dim=0)

            src_pos = torch.linspace(
                0, R - 1, steps=n_latent, device=device, dtype=torch.float32
            )
            left = torch.floor(src_pos).long()
            right = torch.clamp(left + 1, max=R - 1)
            sampled = []
            for i in range(n_latent):
                candidate_idx = torch.stack((left[i], right[i]))
                choice = torch.randint(candidate_idx.shape[0], (1,), device=device)
                sampled.append(reason_ids[candidate_idx[choice]])
            return torch.cat(sampled, dim=0)

        R = reason_ids.shape[0]
        token_groups = []
        if R > n_latent:
            c = _math.ceil(R / n_latent)
            for i in range(0, R, c):
                token_groups.append(reason_ids[i : i + c])
        else:
            for i in range(R):
                token_groups.append(reason_ids[i : i + 1])

        if len(token_groups) < n_latent:
            pad_group = torch.tensor([pad_token_id], device=device, dtype=dtype)
            token_groups = [pad_group for _ in range(n_latent - len(token_groups))] + token_groups
        elif len(token_groups) > n_latent:
            token_groups = token_groups[:n_latent]

        return torch.cat([_sample_from_group(group) for group in token_groups], dim=0)

    def _prepare_latent_inputs(self, inputs_embeds, latent_reason_ids, latent_reason_len, latent_mask):
        """Replace <|think|> embeddings with compressed reason embeddings and cache targets.

        Called BEFORE the LLM forward pass.

        latent_mask encodes positions as:
          positions[0]  = the initial latent predictor position
                          (usually prompt_end, but optionally the initial
                          <|latent_embed|> anchor in interleave mode)
          positions[1:] = all supervised latent positions (standard mode:
                          think tokens; interleave mode: <|latent_embed|>)

        For the latent loss (computed post-LLM), we apply a next-embedding shift:
          positions[:-1] predict targets[:], so the last think token is replaced
          but NOT supervised by the latent head (it only predicts <|start_header_id|>
          via the language head).

        When latent target normalization is enabled (latent_target_norm=True),
        target embeddings are divided by the running std before being used as
        loss targets, while the un-normalized embeddings are used to replace
        think positions in inputs_embeds (the LLM needs the original scale).

        Returns:
          - inputs_embeds with positions[1:] replaced
          - latent_targets_cache: list of target_embeds per batch (or None)
          - latent_positions_cache: list of full position tensors per batch (or None)
          - latent_pad_mask_cache: list of bool masks over target positions (or None)
          - latent_target_supports_cache: per-target token supports for
            Dirichlet latent supervision (or None)
        """
        embed_fn = self._latent_embed_tokens()

        batch_size = inputs_embeds.shape[0]
        latent_targets_cache = []
        latent_positions_cache = []
        latent_pad_mask_cache = []
        latent_target_supports_cache = []
        normalize = getattr(self, "latent_target_norm", False)
        use_dirichlet = hasattr(self, "dirichlet_latent_head")

        with torch.no_grad():
            pad_token_id = getattr(
                self,
                "latent_pad_token_id",
                getattr(self, "think_token_id", self.audio_pad_token_id),
            )
            pad_embed = embed_fn(
                torch.tensor([pad_token_id], device=inputs_embeds.device, dtype=torch.long)
            ).float().squeeze(0)

        for b in range(batch_size):
            positions = latent_mask[b].nonzero(as_tuple=True)[0]
            if positions.shape[0] < 2 or latent_reason_len[b] == 0:
                # Need at least prompt_end + 1 think position
                latent_targets_cache.append(None)
                latent_positions_cache.append(None)
                latent_pad_mask_cache.append(None)
                latent_target_supports_cache.append(None)
                continue

            # positions[1:] are ALL think tokens to replace
            replace_positions = positions[1:]
            n_replace = replace_positions.shape[0]

            reason_ids = latent_reason_ids[b, : latent_reason_len[b]]
            target_embeds, pad_mask = self._build_latent_targets(
                reason_ids, n_replace, embed_fn, pad_embed, return_pad_mask=True
            )
            target_supports = None
            if use_dirichlet:
                support_ids, support_counts = self._build_latent_target_supports(
                    reason_ids, n_replace, pad_token_id
                )
                target_supports = list(zip(support_ids, support_counts))

            # Replace think token embeddings with un-normalized embeddings
            # (the LLM backbone expects the original embedding scale).
            replace_embeds = target_embeds
            noise_std = getattr(self, "latent_noise_std", 0.0)
            if noise_std > 0.0 and self.training:
                noise = torch.randn_like(target_embeds) * noise_std
                replace_embeds = target_embeds + noise
            inputs_embeds[b, replace_positions] = replace_embeds.to(inputs_embeds.dtype)

            # For the latent loss, optionally normalize targets by the
            # running std so the latent head predicts in unit-variance space.
            if normalize:
                self._update_latent_embed_std(target_embeds)
                sigma = self.latent_embed_std.clamp(min=1e-6)
                latent_targets_cache.append(target_embeds / sigma)
            else:
                latent_targets_cache.append(target_embeds)
            latent_positions_cache.append(positions)
            latent_pad_mask_cache.append(pad_mask)
            latent_target_supports_cache.append(target_supports)

        return (
            inputs_embeds,
            latent_targets_cache,
            latent_positions_cache,
            latent_pad_mask_cache,
            latent_target_supports_cache,
        )

    # ------------------------------------------------------------------
    # Latent Accumulate mode
    # ------------------------------------------------------------------
    def _prepare_latent_accumulate_inputs(self, inputs_embeds, latent_reason_ids, latent_reason_len, latent_mask):
        """Prepare inputs for latent accumulate mode.

        Unlike the standard latent mode, <|think|> embeddings are NOT replaced.
        Instead, latent target positions are replaced with target embeddings
        constructed from the reason text, or those targets are added to an
        existing input embedding when either
        latent_accumulate_add_to_last_input=True or
        latent_accumulate_add_to_next_input=True.

        latent_mask encoding:
          1.0 = active think position (latent head input)
          2.0 = latent target position
          3.0 = active think position that also receives the full latent target

        Returns:
          - inputs_embeds with latent target positions updated
          - latent_accum_cache: list of dicts per batch item, each containing:
              'active_pos': active think positions tensor
              'embed_pos': latent target positions tensor
              'targets': target embeddings (n_targets, hidden_size)
              'token_targets': sampled LM targets (n_targets,)
              'target_supports': token supports for Dirichlet latent loss
        """
        embed_fn = self._latent_embed_tokens()

        batch_size = inputs_embeds.shape[0]
        latent_accum_cache = []
        normalize = getattr(self, "latent_target_norm", False)
        use_dirichlet = hasattr(self, "dirichlet_latent_head")
        apply_latent_targets = float(getattr(self, "latent_loss_weight", 1.0)) != 0.0
        apply_token_targets = (
            not apply_latent_targets
            and getattr(self, "latent_accumulate_lm_ce_loss", False)
            and float(getattr(self, "latent_accumulate_lm_ce_loss_weight", 0.0)) > 0.0
        )

        with torch.no_grad():
            pad_token_id = getattr(
                self,
                "latent_pad_token_id",
                getattr(self, "think_token_id", self.audio_pad_token_id),
            )
            pad_embed = embed_fn(
                torch.tensor([pad_token_id], device=inputs_embeds.device, dtype=torch.long)
            ).float().squeeze(0)

        for b in range(batch_size):
            active_pos = ((latent_mask[b] == 1.0) | (latent_mask[b] == 3.0)).nonzero(as_tuple=True)[0]
            embed_pos = ((latent_mask[b] == 2.0) | (latent_mask[b] == 3.0)).nonzero(as_tuple=True)[0]
            n_targets = embed_pos.shape[0]

            if n_targets == 0 or latent_reason_len[b] == 0:
                latent_accum_cache.append(None)
                continue

            reason_ids = latent_reason_ids[b, : latent_reason_len[b]]
            target_embeds, pad_mask = self._build_latent_targets(
                reason_ids, n_targets, embed_fn, pad_embed, return_pad_mask=True
            )
            target_supports = None
            if use_dirichlet:
                support_ids, support_counts = self._build_latent_target_supports(
                    reason_ids, n_targets, pad_token_id
                )
                target_supports = list(zip(support_ids, support_counts))
            token_targets = None
            if getattr(self, "latent_accumulate_lm_ce_loss", False):
                token_targets = self._sample_latent_target_token_ids(
                    reason_ids, n_targets, pad_token_id
                )

            # Apply the full latent target at the chosen target positions.
            replace_embeds = target_embeds
            noise_std = getattr(self, "latent_noise_std", 0.0)
            if noise_std > 0.0 and self.training:
                noise = torch.randn_like(target_embeds) * noise_std
                replace_embeds = target_embeds + noise
            if apply_latent_targets:
                replace_embeds = replace_embeds.to(inputs_embeds.dtype)
                if (
                    getattr(self, "latent_accumulate_add_to_last_input", False)
                    or getattr(self, "latent_accumulate_add_to_next_input", False)
                ):
                    inputs_embeds[b, embed_pos] = inputs_embeds[b, embed_pos] + replace_embeds
                else:
                    inputs_embeds[b, embed_pos] = replace_embeds
            elif apply_token_targets and token_targets is not None:
                with torch.no_grad():
                    token_target_embeds = embed_fn(token_targets).float()
                token_target_embeds = token_target_embeds.to(inputs_embeds.dtype)
                if (
                    getattr(self, "latent_accumulate_add_to_last_input", False)
                    or getattr(self, "latent_accumulate_add_to_next_input", False)
                ):
                    inputs_embeds[b, embed_pos] = inputs_embeds[b, embed_pos] + token_target_embeds
                else:
                    inputs_embeds[b, embed_pos] = token_target_embeds

            # Build targets for loss (optionally normalized)
            if normalize:
                self._update_latent_embed_std(target_embeds)
                sigma = self.latent_embed_std.clamp(min=1e-6)
                loss_targets = target_embeds / sigma
            else:
                loss_targets = target_embeds

            latent_accum_cache.append({
                'active_pos': active_pos,
                'embed_pos': embed_pos,
                'targets': loss_targets,
                'pad_mask': pad_mask,
                'token_targets': token_targets,
                'target_supports': target_supports,
            })

        return inputs_embeds, latent_accum_cache

    def _compute_latent_accumulate_loss(self, hidden_states, latent_accum_cache):
        """Compute latent loss for accumulate mode.

        For Gaussian/EDL heads, each group of n active think positions predicts
        n parts of dimension hidden_size/n which are concatenated before
        comparison with the full target embedding. Dirichlet mode instead
        predicts one full token-mixture embedding per group and therefore
        currently supports only latent_split_n=1.
        """
        import math as _math

        n = int(getattr(self, "latent_split_n", 1))
        batch_size = hidden_states.shape[0]
        total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
        n_valid = 0
        pad_w = float(getattr(self, "latent_pad_loss_weight", 1.0))
        use_dirichlet = hasattr(self, "dirichlet_latent_head")
        use_edl = hasattr(self, "edl_latent_head")

        if use_dirichlet and n != 1:
            raise ValueError("Dirichlet latent loss does not support latent_split_n > 1")

        for b in range(batch_size):
            if latent_accum_cache[b] is None:
                continue

            active_pos = latent_accum_cache[b]['active_pos']
            targets = latent_accum_cache[b]['targets']  # (n_targets, hidden_size)
            pad_mask = latent_accum_cache[b]['pad_mask']
            target_supports = latent_accum_cache[b].get("target_supports")

            n_active = active_pos.shape[0]
            n_groups = n_active // n  # complete groups only
            if n_groups == 0:
                continue

            # Extract hidden states at active think positions
            h = hidden_states[b, active_pos[:n_groups * n]].float()  # (n_groups*n, hidden_size)

            if use_dirichlet:
                target_embeds = targets[:n_groups]
                sigma = None
                if getattr(self, "latent_target_norm", False):
                    sigma = self.latent_embed_std.clamp(min=1e-6).float()

                loss_per_pos = []
                for i in range(n_groups):
                    support_ids, support_counts = target_supports[i]
                    loss_per_pos.append(
                        self._compute_dirichlet_position_loss(
                            h[i : i + 1],
                            target_embeds[i],
                            support_ids,
                            support_counts,
                            sigma=sigma,
                        )
                    )

                loss_per_pos = torch.stack(loss_per_pos)
            elif use_edl:
                gamma, upsilon, alpha, beta = self.edl_latent_head(
                    h.to(self.edl_latent_head.gamma_head.weight.dtype)
                )
                gamma = gamma.float()
                upsilon = upsilon.float()
                alpha = alpha.float()
                beta = beta.float()

                # Concatenate n parts into full-dimensional predictions
                gamma = gamma.reshape(n_groups, -1)       # (n_groups, hidden_size)
                upsilon = upsilon.reshape(n_groups, -1)
                alpha = alpha.reshape(n_groups, -1)
                beta = beta.reshape(n_groups, -1)

                target_embeds = targets[:n_groups]  # (n_groups, hidden_size)

                # Student's t NLL
                scale = beta * (1.0 + upsilon) / (upsilon * alpha)
                nu = 2.0 * alpha
                diff_sq = (target_embeds - gamma) ** 2
                nll = (
                    torch.lgamma(0.5 * (nu + 1.0))
                    - torch.lgamma(0.5 * nu)
                    - 0.5 * torch.log(nu * torch.pi * scale)
                    - 0.5 * (nu + 1.0) * torch.log(1.0 + diff_sq / (nu * scale))
                )
                nll_loss = -nll
                phi = upsilon * (alpha - 1.0) / (beta * (1.0 + upsilon))
                l_mu = phi * torch.abs(target_embeds - gamma)
                loss_per_dim = nll_loss + self.edl_reg_lambda * l_mu
            else:
                mean, logvar = self.latent_head(
                    h.to(self.latent_head.mean_head.weight.dtype)
                )
                mean = mean.float()
                logvar = logvar.float()

                # Concatenate n parts into full-dimensional predictions
                mean = mean.reshape(n_groups, -1)       # (n_groups, hidden_size)
                logvar = logvar.reshape(n_groups, -1)

                target_embeds = targets[:n_groups]  # (n_groups, hidden_size)

                # Soft-MSE loss
                mse = (mean - target_embeds) ** 2
                var = torch.exp(logvar)
                entropy = 0.5 * (1.0 + _math.log(2.0 * _math.pi) + logvar)
                loss_per_dim = mse + var - self.latent_entropy_lambda * entropy

                loss_per_pos = loss_per_dim.mean(dim=-1)
            pos_weights = torch.ones_like(loss_per_pos)
            if pad_mask is not None and pad_w != 1.0:
                pos_weights = torch.where(
                    pad_mask[:n_groups].to(pos_weights.device),
                    torch.full_like(pos_weights, pad_w),
                    pos_weights,
                )
            weight_sum = pos_weights.sum()
            if weight_sum.item() <= 0:
                continue
            total_loss = total_loss + (loss_per_pos * pos_weights).sum() / weight_sum
            n_valid += 1

        if n_valid > 0:
            return total_loss / n_valid
        return total_loss

    def _compute_latent_accumulate_lm_ce_loss(self, hidden_states, latent_accum_cache):
        """Compute LM-head CE loss on accumulate-mode active positions.

        All active positions within the same latent-accumulate group share one
        sampled token target, chosen from the source tokens behind that
        group's latent target embedding.
        """
        n = int(getattr(self, "latent_split_n", 1))
        batch_size = hidden_states.shape[0]
        total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
        n_valid = 0
        pad_w = float(getattr(self, "latent_pad_loss_weight", 1.0))

        for b in range(batch_size):
            if latent_accum_cache[b] is None:
                continue

            active_pos = latent_accum_cache[b]["active_pos"]
            token_targets = latent_accum_cache[b].get("token_targets")
            pad_mask = latent_accum_cache[b]["pad_mask"]
            if token_targets is None:
                continue

            n_active = active_pos.shape[0]
            n_groups = min(n_active // n, token_targets.shape[0])
            if n_groups == 0:
                continue

            h = hidden_states[b, active_pos[: n_groups * n]]
            lm_logits = self._compute_lm_head_logits(h).view(-1, self.vocab_size)
            targets = token_targets[:n_groups].to(lm_logits.device).repeat_interleave(n)
            loss_per_pos = F.cross_entropy(lm_logits, targets, reduction="none")

            pos_weights = torch.ones_like(loss_per_pos)
            if pad_mask is not None and pad_w != 1.0:
                group_weights = torch.where(
                    pad_mask[:n_groups].to(loss_per_pos.device),
                    torch.full((n_groups,), pad_w, device=loss_per_pos.device, dtype=loss_per_pos.dtype),
                    torch.ones((n_groups,), device=loss_per_pos.device, dtype=loss_per_pos.dtype),
                )
                pos_weights = group_weights.repeat_interleave(n)

            weight_sum = pos_weights.sum()
            if weight_sum.item() <= 0:
                continue
            total_loss = total_loss + (loss_per_pos * pos_weights).sum() / weight_sum
            n_valid += 1

        if n_valid > 0:
            return total_loss / n_valid
        return total_loss

    # ------------------------------------------------------------------
    # Scheduled Sampling  (Bengio et al., 2015 — arXiv:1506.03099)
    # ------------------------------------------------------------------
    def _ss_gt_prob(self):
        """Return the ground-truth probability ε for the current step.

        Schedules (from the paper):
          linear:          ε = max(min_prob, 1 − step / k)
          exponential:     ε = max(min_prob, k ^ step)       (k < 1, e.g. 0.99995)
          inverse_sigmoid: ε = max(min_prob, k / (k + exp(step / k)))
        """
        import math as _math

        schedule = getattr(self, "ss_schedule", "none")
        if schedule == "none":
            return 1.0

        raw_step = getattr(self, "ss_global_step", 0)
        step = max(int(raw_step) - getattr(self, "ss_warmup_steps", 0), 0)
        if step == 0:
            return 1.0

        k = getattr(self, "ss_k", 1.0)
        min_prob = getattr(self, "ss_min_gt_prob", 0.0)

        if schedule == "linear":
            eps = 1.0 - step / k
        elif schedule == "exponential":
            eps = k ** step
        elif schedule == "inverse_sigmoid":
            eps = k / (k + _math.exp(step / k))
        else:
            return 1.0

        return max(min_prob, eps)

    def _apply_scheduled_sampling(
        self,
        inputs_embeds,
        latent_targets_cache,
        latent_positions_cache,
        attention_mask,
        position_ids,
    ):
        """Replace some ground-truth think embeddings with model predictions.

        Uses **autoregressive KV-cached** chunk-by-chunk processing so that
        each prediction is conditioned on the *actual* chosen embeddings (GT or
        predicted) at all preceding think positions, faithfully mirroring the
        compounding-error dynamics of inference (Bengio et al., 2015).

        Processing for each batch item proceeds as:

          chunk 0:  [token_0 … prompt_end]          → predict for think_0
          chunk 1:  [prompt_end+1 … think_0]        → predict for think_1
            ⋮
          chunk k:  [think_{k-2}+1 … think_{k-1}]   → predict for think_k

        At each step a coin flip (prob ε for GT) decides whether the *next*
        think position keeps its ground-truth embedding or gets the model's
        prediction.  Because subsequent chunks are processed with the KV cache
        from earlier chunks, later predictions see whichever embedding was
        actually placed at earlier positions.

        Total extra compute ≈ one forward pass (all chunks together span the
        prefix up to the last supervised position).

        The *latent_targets_cache* is left unchanged so the latent loss still
        supervises toward ground truth.
        """
        gt_prob = self._ss_gt_prob()
        if gt_prob >= 1.0:
            return inputs_embeds

        backbone = (self.model.model
                     if self.backbone_setting[0] == "lora"
                     else self.model)
        use_dirichlet = hasattr(self, "dirichlet_latent_head")
        use_edl = hasattr(self, "edl_latent_head")
        latent_layer = int(getattr(self, "latent_head_layer", -1))

        # Trainer sets config.use_cache = False and enables gradient
        # checkpointing for training.  Gradient checkpointing discards
        # intermediate activations (including KV caches) for recomputation
        # during backward — but this pass is entirely no-grad, so
        # checkpointing is unnecessary and would destroy the KV cache.
        # Temporarily restore both settings for the scheduled sampling pass.
        orig_use_cache = backbone.config.use_cache
        backbone.config.use_cache = True

        grad_ckpt_enabled = backbone.is_gradient_checkpointing
        if grad_ckpt_enabled:
            backbone.gradient_checkpointing_disable()

        with torch.no_grad():
            for b in range(inputs_embeds.shape[0]):
                positions = latent_positions_cache[b]
                if positions is None or positions.shape[0] < 2:
                    continue

                past_key_values = None
                chunk_start = 0

                for i in range(positions.shape[0] - 1):
                    current_pos = positions[i].item()
                    next_think_pos = positions[i + 1].item()

                    # Chunk: from end of previous chunk up to current_pos
                    chunk_end = current_pos + 1
                    chunk = inputs_embeds[b : b + 1, chunk_start:chunk_end]

                    chunk_pos_ids = torch.arange(
                        chunk_start, chunk_end,
                        device=inputs_embeds.device,
                    ).unsqueeze(0)

                    # Attention mask covers all cached + new tokens
                    past_len = (
                        past_key_values[0][0].shape[2]
                        if past_key_values is not None
                        else 0
                    )
                    chunk_attn = torch.ones(
                        1, past_len + chunk.shape[1],
                        device=inputs_embeds.device,
                        dtype=(attention_mask.dtype
                               if attention_mask is not None
                               else torch.long),
                    )

                    out = backbone(
                        input_ids=None,
                        inputs_embeds=chunk,
                        attention_mask=chunk_attn,
                        position_ids=chunk_pos_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_attentions=False,
                        output_hidden_states=(latent_layer != -1),
                        return_dict=True,
                    )

                    if latent_layer == -1:
                        hidden = out.last_hidden_state[0, -1:]  # (1, hidden)
                    else:
                        hidden = out.hidden_states[latent_layer][0, -1:]
                    past_key_values = out.past_key_values

                    # Predict embedding for next think position
                    if use_dirichlet:
                        pred_embed = self._predict_dirichlet_latent(
                            hidden, sample=False
                        )["mean_embed"]
                    elif use_edl:
                        dtype = self.edl_latent_head.gamma_head.weight.dtype
                        gamma, _, _, _ = self.edl_latent_head(hidden.to(dtype))
                        pred_embed = gamma.squeeze(0)
                    else:
                        dtype = self.latent_head.mean_head.weight.dtype
                        mean, _ = self.latent_head(hidden.to(dtype))
                        pred_embed = mean.squeeze(0)

                    # Coin flip: keep ground-truth (prob ε) or use prediction.
                    # For Gaussian latent heads, target normalization means the
                    # head predicts in unit-variance space; rescale back before
                    # placing the embedding into the backbone inputs.
                    if torch.rand(1).item() > gt_prob:
                        replace = pred_embed
                        if not use_dirichlet and getattr(self, "latent_target_norm", False):
                            replace = replace * self.latent_embed_std.clamp(min=1e-6)
                        inputs_embeds[b, next_think_pos] = replace.to(
                            inputs_embeds.dtype
                        )

                    chunk_start = chunk_end

        backbone.config.use_cache = orig_use_cache
        if grad_ckpt_enabled:
            backbone.gradient_checkpointing_enable()

        return inputs_embeds

    def _compute_reason_level_loss(self, hidden_states, reason_level_positions, reason_level_labels):
        reason_level_labels = reason_level_labels.to(hidden_states.device)
        mask = reason_level_labels != -100
        if not mask.any():
            return torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)

        positions = reason_level_positions.to(hidden_states.device)
        positions = positions.clamp(min=0, max=hidden_states.shape[1] - 1)
        batch_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        h = hidden_states[batch_idx[mask], positions[mask]].float()
        targets = reason_level_labels[mask].to(hidden_states.device)
        dtype = self.reason_level_head.classifier.weight.dtype
        logits = self.reason_level_head(h.to(dtype))
        return F.cross_entropy(logits.float(), targets)

    def _compute_duplex_loss(self, hidden_states, duplex_labels):
        """Compute binary cross-entropy loss for duplex (listen/speak) prediction.

        duplex_labels: (batch, seq_len) with -100 at non-supervised positions,
        0 (listen) or 1 (speak) at supervised positions (last audio_pad per time block).

        When the duplex head uses a transformer, each batch item is processed
        independently so that causal attention cannot leak across samples.
        """
        mask = duplex_labels != -100
        if not mask.any():
            return torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)

        detach = getattr(self, "duplex_detach_hidden", False)
        dtype = self.duplex_head.classifier.weight.dtype

        if getattr(self.duplex_head, "use_transformer", False):
            # Process each batch item independently to prevent cross-sample
            # attention leakage in the causal transformer.
            all_logits = []
            all_targets = []
            for b in range(hidden_states.shape[0]):
                b_mask = mask[b]
                if not b_mask.any():
                    continue
                h = hidden_states[b, b_mask].float()
                if detach:
                    h = h.detach()
                logits = self.duplex_head(h.to(dtype))
                all_logits.append(logits)
                all_targets.append(duplex_labels[b, b_mask])
            if not all_logits:
                return torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
            return F.cross_entropy(torch.cat(all_logits, dim=0).float(),
                                   torch.cat(all_targets, dim=0))

        # Simple linear classifier: no attention, safe to batch all positions.
        h = hidden_states[mask].float()
        if detach:
            h = h.detach()
        targets = duplex_labels[mask]
        logits = self.duplex_head(h.to(dtype))
        return F.cross_entropy(logits.float(), targets)

    def _compute_latent_loss(self, hidden_states, latent_targets_cache, latent_positions_cache, latent_pad_mask_cache=None):
        """Compute soft-MSE latent loss (CoLaR Eq. 3) with next-embedding shift.

        At position k, the latent head predicts the target at position k+1.
        This means we use positions[:-1] as inputs and targets[1:] as targets.
        """
        import math as _math

        batch_size = hidden_states.shape[0]
        total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
        n_valid = 0
        pad_w = float(getattr(self, "latent_pad_loss_weight", 1.0))

        for b in range(batch_size):
            if latent_targets_cache[b] is None:
                continue

            positions = latent_positions_cache[b]
            target_embeds = latent_targets_cache[b]
            pad_mask = None if latent_pad_mask_cache is None else latent_pad_mask_cache[b]

            # Next-embedding prediction shift: position k predicts target k+1
            if positions.shape[0] < 2:
                continue
            h = hidden_states[b, positions[:-1]].float()

            mean, logvar = self.latent_head(h.to(self.latent_head.mean_head.weight.dtype))
            mean = mean.float()
            logvar = logvar.float()

            # Soft-MSE: (mu - e)^2 + sigma^2 - lambda/2 * (1 + log(2pi) + logvar)
            mse = (mean - target_embeds) ** 2
            var = torch.exp(logvar)
            entropy = 0.5 * (1.0 + _math.log(2.0 * _math.pi) + logvar)

            loss_per_dim = mse + var - self.latent_entropy_lambda * entropy
            loss_per_pos = loss_per_dim.mean(dim=-1)
            pos_weights = torch.ones_like(loss_per_pos)
            if pad_mask is not None and pad_w != 1.0:
                pos_weights = torch.where(
                    pad_mask.to(pos_weights.device),
                    torch.full_like(pos_weights, pad_w),
                    pos_weights,
                )
            weight_sum = pos_weights.sum()
            if weight_sum.item() <= 0:
                continue
            total_loss = total_loss + (loss_per_pos * pos_weights).sum() / weight_sum
            n_valid += 1

        if n_valid > 0:
            return total_loss / n_valid
        return total_loss

    def _compute_dirichlet_latent_loss(
        self,
        hidden_states,
        latent_targets_cache,
        latent_positions_cache,
        latent_target_supports_cache,
        latent_pad_mask_cache=None,
    ):
        """Compute latent loss when embeddings are generated from a Dirichlet token mixture."""
        batch_size = hidden_states.shape[0]
        total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
        n_valid = 0
        pad_w = float(getattr(self, "latent_pad_loss_weight", 1.0))
        sigma = None
        if getattr(self, "latent_target_norm", False):
            sigma = self.latent_embed_std.clamp(min=1e-6).float()

        for b in range(batch_size):
            if latent_targets_cache[b] is None:
                continue

            positions = latent_positions_cache[b]
            target_embeds = latent_targets_cache[b]
            target_supports = latent_target_supports_cache[b]
            pad_mask = None if latent_pad_mask_cache is None else latent_pad_mask_cache[b]

            if positions.shape[0] < 2:
                continue
            h = hidden_states[b, positions[:-1]].float()

            loss_per_pos = []
            for i in range(h.shape[0]):
                support_ids, support_counts = target_supports[i]
                loss_per_pos.append(
                    self._compute_dirichlet_position_loss(
                        h[i : i + 1],
                        target_embeds[i],
                        support_ids,
                        support_counts,
                        sigma=sigma,
                    )
                )

            loss_per_pos = torch.stack(loss_per_pos)
            pos_weights = torch.ones_like(loss_per_pos)
            if pad_mask is not None and pad_w != 1.0:
                pos_weights = torch.where(
                    pad_mask.to(pos_weights.device),
                    torch.full_like(pos_weights, pad_w),
                    pos_weights,
                )
            weight_sum = pos_weights.sum()
            if weight_sum.item() <= 0:
                continue
            total_loss = total_loss + (loss_per_pos * pos_weights).sum() / weight_sum
            n_valid += 1

        if n_valid > 0:
            return total_loss / n_valid
        else:
            con_dummy, temp_dummy, scale_dummy = self.dirichlet_latent_head(hidden_states)
            total_loss = con_dummy + temp_dummy
            if scale_dummy is not None:
                total_loss += scale_dummy
            total_loss = 0. * total_loss.mean()
        return total_loss

    def _compute_edl_latent_loss(self, hidden_states, latent_targets_cache, latent_positions_cache, latent_pad_mask_cache=None):
        """Compute EDL (DEER) latent loss with NIG prior and next-embedding shift.

        Implements the per-observation NLL loss (Eq. 4) and the Lµ regulariser
        from Wu et al. (ACL 2023), adapted for latent embedding prediction.

        At position k, the EDL head predicts the NIG hyper-parameters for position k+1.
        """
        batch_size = hidden_states.shape[0]
        total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
        n_valid = 0
        pad_w = float(getattr(self, "latent_pad_loss_weight", 1.0))

        for b in range(batch_size):
            if latent_targets_cache[b] is None:
                continue

            positions = latent_positions_cache[b]
            target_embeds = latent_targets_cache[b]  # (n_positions, hidden_size)
            pad_mask = None if latent_pad_mask_cache is None else latent_pad_mask_cache[b]

            if positions.shape[0] < 2:
                continue
            h = hidden_states[b, positions[:-1]].float()

            gamma, upsilon, alpha, beta = self.edl_latent_head(
                h.to(self.edl_latent_head.gamma_head.weight.dtype)
            )
            gamma = gamma.float()
            upsilon = upsilon.float()
            alpha = alpha.float()
            beta = beta.float()

            # --- NLL: negative log marginal likelihood (Student's t) per dimension ---
            # p(y|Ω) = St_{2α}(y | γ, β(1+υ)/(υα))
            # log p = lgamma(α+0.5) - lgamma(α) - 0.5*log(π/υ)
            #         - 0.5*log(2β(1+υ)/(υ)) ... simplified below
            #         -(α+0.5)*log(1 + υ(y-γ)²/(2β(1+υ)))
            # We use the form from the paper Eq.(2):
            scale = beta * (1.0 + upsilon) / (upsilon * alpha)  # β(1+υ)/(υα)
            nu = 2.0 * alpha  # degrees of freedom

            diff_sq = (target_embeds - gamma) ** 2
            # log St_ν(y|r,s) = lgamma((ν+1)/2) - lgamma(ν/2)
            #                   - 0.5*log(ν*π*s) - ((ν+1)/2)*log(1 + (y-r)²/(ν*s))
            nll = (
                torch.lgamma(0.5 * (nu + 1.0))
                - torch.lgamma(0.5 * nu)
                - 0.5 * torch.log(nu * torch.pi * scale)
                - 0.5 * (nu + 1.0) * torch.log(1.0 + diff_sq / (nu * scale))
            )
            nll_loss = -nll  # negative log-likelihood

            # --- Lµ regulariser: Φ * |y - γ| ---
            # Φ = 1/Var[y] = υ(α-1)/(β(1+υ))
            phi = upsilon * (alpha - 1.0) / (beta * (1.0 + upsilon))
            l_mu = phi * torch.abs(target_embeds - gamma)

            loss_per_dim = nll_loss + self.edl_reg_lambda * l_mu
            loss_per_pos = loss_per_dim.mean(dim=-1)
            pos_weights = torch.ones_like(loss_per_pos)
            if pad_mask is not None and pad_w != 1.0:
                pos_weights = torch.where(
                    pad_mask.to(pos_weights.device),
                    torch.full_like(pos_weights, pad_w),
                    pos_weights,
                )
            weight_sum = pos_weights.sum()
            if weight_sum.item() <= 0:
                continue
            total_loss = total_loss + (loss_per_pos * pos_weights).sum() / weight_sum
            n_valid += 1

        if n_valid > 0:
            return total_loss / n_valid
        return total_loss

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
            if inputs_embeds is not None:
                batch_size, sequence_length = inputs_embeds.shape[:2]
                device = inputs_embeds.device
            else:
                batch_size, sequence_length = input_ids.shape
                device = input_ids.device

            dtype = self._lm_head_dtype()
            min_dtype = torch.finfo(dtype).min

            attention_mask = _prepare_4d_causal_attention_mask_with_cache_position(
                attention_mask,
                sequence_length=sequence_length,
                target_length=past_key_values.get_max_length(),
                dtype=dtype,
                device=device,
                min_dtype=min_dtype,
                cache_position=cache_position,
                batch_size=batch_size,
            )

        env_fbank_feature = kwargs.get("env_fbank_feature", None)
        env_fbank_feature_len = kwargs.get("env_fbank_feature_len", None)
        assist_fbank_feature = kwargs.get("assist_fbank_feature", None)
        assist_fbank_feature_len = kwargs.get("assist_fbank_feature_len", None)
        n_speech_tokens = kwargs.get("n_speech_tokens", None)

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "env_fbank_feature": env_fbank_feature,
                "env_fbank_feature_len": env_fbank_feature_len,
                "assist_fbank_feature": assist_fbank_feature,
                "assist_fbank_feature_len": assist_fbank_feature_len,
                "n_speech_tokens": n_speech_tokens,
            }
        )
        return model_inputs

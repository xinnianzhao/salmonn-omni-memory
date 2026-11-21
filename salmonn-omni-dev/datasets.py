
import os
import sys
import json
import math
import glob
import random

import torch
import torchaudio
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import kaldifeat
from lhotse import Fbank, FbankConfig
import pandas as pd
from scipy.io import wavfile
from scipy import signal
import librosa
import numpy as np

from audiolib import audioread, segmental_snr_mixer, is_clipped

# [Yu] check before release
from cosyvoice.cli.cosyvoice import CosyVoice2


temp = pd.read_csv('/mnt/bn/audio-visual-llm-data3/datasets/DNS/RIR_table_simple.csv', skiprows=[1], sep=',', header=None,  names=['wavfile','channel','T60_WB','C50_WB','isRealRIR'])
rir_wav = temp['wavfile'][1:] # 115413
rir_channel = temp['channel'][1:]
rir_t60 = temp['T60_WB'][1:]
rir_isreal= temp['isRealRIR'][1:]

rir_wav2 = [w.replace('\\', '/') for w in rir_wav]
rir_channel2 = [w for w in rir_channel]
rir_t60_2 = [w for w in rir_t60]
rir_isreal2= [w for w in rir_isreal]

myrir =[]
mychannel=[]
myt60=[]

lower_t60=0.3
upper_t60=1.3

all_indices= [i for i, x in enumerate(rir_isreal2)]

chosen_i = []
for i in all_indices:
    if (float(rir_t60_2[i]) >= lower_t60) and (float(rir_t60_2[i]) <= upper_t60):
        chosen_i.append(i)

myrir= [rir_wav2[i] for i in chosen_i]
mychannel = [rir_channel2[i] for i in chosen_i]
myt60 = [rir_t60_2[i] for i in chosen_i]

noisefilenames = glob.glob(os.path.join('/mnt/bn/audio-visual-llm-data3/datasets/DNS/datasets_fullband/noise_fullband', '*.wav'))


def add_pyreverb(clean_speech, rir):
    
    reverb_speech = signal.fftconvolve(clean_speech, rir, mode="full")
    
    # make reverb_speech same length as clean_speech
    reverb_speech = reverb_speech[0 : clean_speech.shape[0]]

    return reverb_speech


def build_audio(is_clean, index, audio_samples_length=-1):
    '''Construct an audio signal from source files'''

    fs_output = 16000
    silence_length = 0.2

    output_audio = np.zeros(0)
    remaining_length = audio_samples_length
    files_used = []
    clipped_files = []

    source_files = noisefilenames
    idx = index

    # initialize silence
    silence = np.zeros(int(fs_output*silence_length))

    # iterate through multiple clips until we have a long enough signal
    tries_left = 20
    while remaining_length > 0 and tries_left > 0:

        # read next audio file and resample if necessary

        idx = (idx + 1) % np.size(source_files)
        input_audio, fs_input = audioread(source_files[idx])
        if input_audio is None:
            sys.stderr.write("WARNING: Cannot read file: %s\n" % source_files[idx])
            continue
        if fs_input != fs_output:
            input_audio = librosa.resample(input_audio, orig_sr=fs_input, target_sr=fs_output)

        # if current file is longer than remaining desired length, and this is
        # noise generation or this is training set, subsample it randomly
        if len(input_audio) > remaining_length:
            idx_seg = np.random.randint(0, len(input_audio)-remaining_length)
            input_audio = input_audio[idx_seg:idx_seg+remaining_length]

        # check for clipping, and if found move onto next file
        if is_clipped(input_audio):
            clipped_files.append(source_files[idx])
            tries_left -= 1
            continue

        # concatenate current input audio to output audio stream
        files_used.append(source_files[idx])
        output_audio = np.append(output_audio, input_audio)
        remaining_length -= len(input_audio)

        # add some silence if we have not reached desired audio length
        if remaining_length > 0:
            silence_len = min(remaining_length, len(silence))
            output_audio = np.append(output_audio, silence[:silence_len])
            remaining_length -= silence_len

    return output_audio, files_used, clipped_files, idx


def gen_audio(is_clean, index, audio_samples_length=-1):
    '''Calls build_audio() to get an audio signal, and verify that it meets the
       activity threshold'''

    clipped_files = []
    low_activity_files = []
    # if audio_samples_length == -1:
    #     audio_samples_length = int(params['audio_length']*params['fs'])
    if is_clean:
        activity_threshold = 0.6
    else:
        activity_threshold = 0.0

    while True:
        audio, source_files, new_clipped_files, index = \
            build_audio(is_clean, index, audio_samples_length)

        clipped_files += new_clipped_files
        if len(audio) < audio_samples_length:
            continue

        if activity_threshold == 0.0:
            break

    return audio, source_files, clipped_files, low_activity_files, index


def mix_noise(clean, noise_index, add_rev=False, add_noise=False, ref_clean=None):
    try:
        orig_clean = clean.copy()

        if add_rev:
            rir_index = random.randint(0,len(myrir)-1)
            my_rir = os.path.normpath(os.path.join("/mnt/bn/audio-visual-llm-data3/datasets/DNS/datasets_fullband/", myrir[rir_index][9:]))
            fs_rir,samples_rir = wavfile.read(my_rir)

            my_channel = mychannel[rir_index]

            if samples_rir.ndim==1:
                samples_rir_ch = np.array(samples_rir)
                
            elif my_channel > 1:
                samples_rir_ch = samples_rir[:, my_channel -1]
            else:
                samples_rir_ch = samples_rir[:, my_channel -1]

            clean = add_pyreverb(clean, samples_rir_ch)
            if ref_clean is not None:
                ref_clean = add_pyreverb(ref_clean, samples_rir_ch)

        if add_noise:
            noise, noise_sf, noise_cf, noise_laf, noise_index = gen_audio(False, noise_index, len(clean))

            snr = np.random.randint(10, 20)
            clean_snr, noise_snr, noisy_snr, target_level = segmental_snr_mixer(clean=clean, noise=noise, snr=snr, ref_clean=ref_clean)
            clean = noisy_snr

        if is_clipped(clean):
            max_val = np.max(np.abs(clean))
            if max_val > 0:
                clean = clean / max_val
            else:
                return orig_clean
            
    except:
        pass

    return clean


class SALMONN_omni_Dataset(Dataset):
    def __init__(self, model_args, data_args, tokenizer):
        super().__init__()

        self.model_args = model_args
        self.data_args = data_args
        self.tokenizer = tokenizer

        self.audio_pad_token_id = self.tokenizer.audio_pad_token_id

        self.max_seq_len = data_args.max_seq_len
        self.max_audio_len = data_args.max_audio_len

        self.delta = data_args.delta
        self.template = data_args.template
        self.backbone = model_args.backbone
        self.speech_synthesizer_type = model_args.speech_synthesizer_type
        self.lhotse_fbank = data_args.lhotse_fbank
        self.add_assist_stream = model_args.add_assist_stream
        self.simple_mode = model_args.get("simple_mode", False)
        self.num_audio_embs = data_args.num_audio_embs * 2 if (self.add_assist_stream and not self.simple_mode) else data_args.num_audio_embs
        self.num_text_tokens = data_args.num_text_tokens
        self.think_loss_weight = data_args.think_loss_weight
        self.shift_loss_weight = data_args.shift_loss_weight
        self.listen_loss_weight = data_args.get("listen_loss_weight", 0.1)
        self.speak_loss_weight = data_args.get("speak_loss_weight", 0.1)
        self.turn_wise_encode = data_args.turn_wise_encode
        self.barge_in_ratio = data_args.barge_in_ratio
        self.diff_shift = data_args.diff_shift
        self.rev_noise_ratio = data_args.get("rev_noise_ratio", 0.)
        self.random_echo = data_args.get("random_echo", False)
        self.random_echo_v2 = data_args.get("random_echo_v2", False)
        self.simple_mode_echo_ratio = float(data_args.get("simple_mode_echo_ratio", 1.0))
        self.use_bc_prompt = data_args.get("use_bc_prompt", False)
        self.flexible_conv = data_args.get("flexible_conv", False)
        sim_topic_shift = data_args.get("sim_topic_shift", 0.0)
        if isinstance(sim_topic_shift, bool):
            sim_topic_shift = 1.0 if sim_topic_shift else 0.0
        self.sim_topic_shift = float(sim_topic_shift)
        if self.sim_topic_shift < 0.0 or self.sim_topic_shift > 1.0:
            raise ValueError("sim_topic_shift must be in [0, 1]")
        self.use_multi_speaker_prompt = data_args.get("use_multi_speaker_prompt", False)
        self.num_reason_tokens = data_args.get("num_reason_tokens", 10)
        self.reason_loss_weight = data_args.get("reason_loss_weight", 0.)
        self.reason_level_loss_weight = float(data_args.get("reason_level_loss_weight", 0.))
        self.disable_clause_qa_reason = data_args.get("disable_clause_qa_reason", False)
        self.same_prompt = data_args.get("same_prompt", False)
        self.add_eor_token = model_args.get("add_eor_token", False)
        self.reason_before_speak = data_args.get("reason_before_speak", False)
        self.latent_explicit_reason = data_args.get("latent_explicit_reason", False)
        self.add_clause_sep_token = model_args.get("add_clause_sep_token", False)
        self.add_end_of_speech = model_args.get("add_end_of_speech", False)
        self.enable_latent_reasoning = model_args.get("enable_latent_reasoning", False)
        self.add_duplex_head = model_args.get("add_duplex_head", False)
        self.add_reason_level_head = model_args.get("add_reason_level_head", False)
        if self.template in ("short", "short_v2"):
            if self.add_duplex_head:
                raise ValueError(f"template={self.template} is not compatible with add_duplex_head")
            self.listen_token_id = self.tokenizer.convert_tokens_to_ids("<|listen|>")
            self.speak_token_id = self.tokenizer.convert_tokens_to_ids("<|speak|>")
        if self.template == "short":
            self.think_token_id = self.tokenizer.convert_tokens_to_ids("<|think|>")
        if self.template == "short_v2":
            self.add_clause_sep_token = True
            self.add_end_of_speech = True
            self.clause_sep_token_id = self.tokenizer.convert_tokens_to_ids("<|clause_sep|>")
            self.eot_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            self.end_of_clause_token_id = self.tokenizer.convert_tokens_to_ids("<|end_of_clause|>")
            self.end_of_speech_token_id = self.tokenizer.convert_tokens_to_ids("<|end_of_speech|>")
        self.latent_reason_use_question = model_args.get("latent_reason_use_question", False)
        self.latent_asr = model_args.get("latent_asr", False)
        self.latent_target_interpolate = model_args.get("latent_target_interpolate", False)
        self.latent_target_interpolate_actual_count = model_args.get(
            "latent_target_interpolate_actual_count", False
        )
        self.latent_pad_with_ellipsis = model_args.get("latent_pad_with_ellipsis", False)
        self.latent_accumulate = model_args.get("latent_accumulate", False)
        self.latent_accumulate_interleave = model_args.get(
            "latent_accumulate_interleave", False
        )
        self.use_init_latent_embed = model_args.get("use_init_latent_embed", False)
        self.latent_accumulate_interleave_ce_loss_weight = data_args.get(
            "latent_accumulate_interleave_ce_loss_weight", 0.0
        )
        self.latent_freq = int(model_args.get("latent_freq", 1))
        self.latent_split_n = int(model_args.get("latent_split_n", 1))
        self.latent_accumulate_add_to_last_input = model_args.get(
            "latent_accumulate_add_to_last_input", False
        )
        self.latent_accumulate_add_to_next_input = model_args.get(
            "latent_accumulate_add_to_next_input", False
        )
        if self.latent_accumulate_interleave:
            if self.latent_split_n != 1:
                raise ValueError(
                    "latent_accumulate_interleave currently requires latent_split_n=1"
                )
            if (
                self.latent_accumulate_add_to_last_input
                or self.latent_accumulate_add_to_next_input
            ):
                raise ValueError(
                    "latent_accumulate_interleave does not support "
                    "latent_accumulate_add_to_last_input or "
                    "latent_accumulate_add_to_next_input"
                )
        elif self.use_init_latent_embed:
            raise ValueError("use_init_latent_embed requires latent_accumulate_interleave=True")
        self.use_text_question = data_args.get("use_text_question", False)

        self.data = json.load(open(data_args.dataset_dir, "r"))
        if self.sim_topic_shift > 0.0:
            self.sim_topic_shift_data = {
                item["id"]: item
                for item in self.data
                if item.get("task") == "conv"
                and not item.get("barge_in", False)
                and "id" in item
            }
            self.sim_topic_shift_ids = list(self.sim_topic_shift_data.keys())
        else:
            self.sim_topic_shift_data = {}
            self.sim_topic_shift_ids = []
        if self.same_prompt:
            self.prompts = {
                "asr": "Generate a transcript of the speech.",
                "qa": "",
                "clause_qa": "",
            }
        else:
            self.prompts = {
                "asr": "Generate a transcript of the speech.",
                "qa": "Please answer the question.",
                "clause_qa": "Please answer the question.",
            }

        self.context_independent_barge_in_data = json.load(open(data_args.context_independent_barge_in_data, "r"))
        self.backchanneling_data = json.load(open(data_args.backchanneling_data, "r"))
        if data_args.get("reason_question_data", None) is not None:
            self.reason_question_data = json.load(open(data_args.reason_question_data, "r"))

        if self.lhotse_fbank:
            self.fbank = Fbank(FbankConfig(num_mel_bins=128))
        else:
            opts = kaldifeat.FbankOptions()
            opts.frame_opts.dither = 0
            opts.frame_opts.snip_edges = False
            opts.frame_opts.samp_freq = 16000 # only support 16k audio
            opts.mel_opts.num_bins = 80 # 80-bin
            opts.mel_opts.high_freq = -400
            self.fbank = kaldifeat.Fbank(opts)

        if self.speech_synthesizer_type == "cosy":
            self.cosyvoice = CosyVoice2("/mnt/bn/audio-visual-llm-data6/ckpts/CosyVoice2-0.5B", load_jit=False, load_trt=False, fp16=False)

    def __len__(self):
        return len(self.data)

    def _sample_topic_shift_item(self, current_id):
        candidate_ids = [
            sample_id
            for sample_id in self.sim_topic_shift_ids
            if sample_id != current_id
        ]
        if len(candidate_ids) == 0:
            return None
        return self.sim_topic_shift_data[random.choice(candidate_ids)]
    
    def _finalize_sample(self, sample):
        """Add default (empty) latent reasoning / duplex fields when enabled."""
        if self.enable_latent_reasoning and "latent_reason_ids" not in sample:
            sample["latent_reason_ids"] = torch.zeros(self.max_seq_len, dtype=torch.long)
            sample["latent_reason_len"] = 0
            sample["latent_mask"] = torch.zeros(self.max_seq_len, dtype=torch.float32)
        if self.add_duplex_head and "duplex_labels" not in sample:
            sample["duplex_labels"] = torch.full((self.max_seq_len,), -100, dtype=torch.long)
        if self.add_reason_level_head and "reason_level_label" not in sample:
            sample["reason_level_label"] = -100
            sample["reason_level_position"] = 0
        return sample

    def _tokenize_no_special(self, text):
        return self.tokenizer(
            text,
            padding=False,
            return_token_type_ids=False,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]

    def _short_state_loss_weight(self, state_token_id):
        if int(state_token_id) == int(self.listen_token_id):
            return float(self.listen_loss_weight)
        return float(self.speak_loss_weight)

    def _short_new_builder(self):
        return {
            "input_ids": [],
            "input_type_ids": [],
            "labels": [],
            "loss_weights": [],
            "pending_label": None,
            "pending_weight": 1.0,
            "suppress_next_think_label": False,
        }

    def _short_append_token(self, builder, token_id, input_type_id=0, label=None, loss_weight=1.0):
        if torch.is_tensor(token_id):
            token_id = int(token_id.item())
        if label is None and builder["pending_label"] is not None:
            label = builder["pending_label"]
            loss_weight = builder["pending_weight"]
            builder["pending_label"] = None
            builder["pending_weight"] = 1.0
        if label is None:
            label = -100
        elif torch.is_tensor(label):
            label = int(label.item())

        builder["input_ids"].append(int(token_id))
        builder["input_type_ids"].append(int(input_type_id))
        builder["labels"].append(int(label))
        builder["loss_weights"].append(float(loss_weight))

    def _short_append_ids(self, builder, token_ids, input_type_id=0):
        if torch.is_tensor(token_ids):
            token_ids = token_ids.tolist()
        for token_id in token_ids:
            self._short_append_token(builder, token_id, input_type_id=input_type_id)

    def _short_set_next_label(self, builder, label, loss_weight=1.0):
        if torch.is_tensor(label):
            label = int(label.item())
        builder["pending_label"] = int(label)
        builder["pending_weight"] = float(loss_weight)

    def _short_append_end_of_speech(self, builder):
        end_of_speech_ids = self._tokenize_no_special("<|end_of_speech|>")
        assert len(end_of_speech_ids) == 1, "<|end_of_speech|> should be a single token"
        assert builder["pending_label"] is None, "pending label before <|end_of_speech|>"
        end_of_speech_id = int(end_of_speech_ids[0].item())
        self._short_append_token(
            builder,
            end_of_speech_id,
            label=self.think_token_id,
            loss_weight=self.think_loss_weight,
        )
        builder["suppress_next_think_label"] = True

    def _short_mark_last_as_tts(self, builder, use_tts):
        if use_tts and len(builder["input_type_ids"]) > 0:
            builder["input_type_ids"][-1] = 1

    def _short_audio_pad_ids(self):
        return [self.audio_pad_token_id] * self.num_audio_embs

    def _short_user_header_ids(self):
        return self._tokenize_no_special("<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>")

    def _short_assistant_header_ids(self):
        return self._tokenize_no_special("<|start_header_id|>assistant<|end_header_id|>\n\n")

    def _short_begin_ids(self):
        return self._tokenize_no_special("<|begin_of_text|>")

    def _short_append_audio_pads(self, builder):
        self._short_append_ids(builder, self._short_audio_pad_ids())

    def _short_append_initial_user_blocks(self, builder, n_time_block, next_state_token_id):
        n_time_block = max(int(n_time_block), 1)
        first_state = self.listen_token_id if n_time_block > 1 else next_state_token_id
        self._short_append_ids(builder, self._short_begin_ids())
        self._short_append_audio_pads(builder)
        self._short_set_next_label(
            builder,
            first_state,
            self._short_state_loss_weight(first_state),
        )
        self._short_append_ids(builder, self._short_user_header_ids())

        for block_idx in range(1, n_time_block):
            state_token_id = next_state_token_id if block_idx == n_time_block - 1 else self.listen_token_id
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                state_token_id,
                self._short_state_loss_weight(state_token_id),
            )

    def _short_append_user_blocks(self, builder, n_time_block, next_state_token_id, add_user_header=True):
        n_time_block = max(int(n_time_block), 1)
        if not add_user_header:
            for block_idx in range(n_time_block):
                state_token_id = next_state_token_id if block_idx == n_time_block - 1 else self.listen_token_id
                self._short_append_audio_pads(builder)
                self._short_set_next_label(
                    builder,
                    state_token_id,
                    self._short_state_loss_weight(state_token_id),
                )
            return

        first_state = self.listen_token_id if n_time_block > 1 else next_state_token_id
        self._short_append_audio_pads(builder)
        self._short_set_next_label(
            builder,
            first_state,
            self._short_state_loss_weight(first_state),
        )
        self._short_append_ids(builder, self._short_user_header_ids())

        for block_idx in range(1, n_time_block):
            state_token_id = next_state_token_id if block_idx == n_time_block - 1 else self.listen_token_id
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                state_token_id,
                self._short_state_loss_weight(state_token_id),
            )

    def _short_append_answer_targets(self, builder, target_ids, use_tts=False):
        if torch.is_tensor(target_ids):
            target_ids = target_ids.tolist()
        for target_idx, target_id in enumerate(target_ids):
            self._short_mark_last_as_tts(builder, use_tts)
            self._short_set_next_label(builder, target_id, 1.0)
            if target_idx < len(target_ids) - 1:
                self._short_append_token(builder, target_id)

    def _short_append_speak_blocks(
        self,
        builder,
        answer_ids,
        n_time_block=None,
        final_state_token_id=None,
        use_tts=False,
        add_assistant_header=True,
        initial_context_token_id=None,
        materialize_final_token_block=False,
        require_padding_block=False,
        initial_text_idx=0,
        next_initial_token_id=None,
        next_initial_use_tts=None,
        end_with_user_header=False,
        add_end_of_speech=False,
    ):
        if torch.is_tensor(answer_ids):
            answer_ids = answer_ids.to(dtype=torch.long)
        else:
            answer_ids = torch.tensor(answer_ids, dtype=torch.long)
        assert len(answer_ids) > 0, "answer is empty"

        if final_state_token_id is None:
            final_state_token_id = self.speak_token_id
        initial_text_idx = int(initial_text_idx)
        assert 0 <= initial_text_idx <= len(answer_ids), "invalid initial_text_idx"
        n_remaining_text_tokens = len(answer_ids) - initial_text_idx
        min_text_blocks = math.ceil(n_remaining_text_tokens / self.num_text_tokens)
        if initial_text_idx > 0:
            min_text_blocks = max(min_text_blocks, 1)
        starts_after_speak_decision = (
            builder["pending_label"] is not None
            and int(builder["pending_label"]) == int(self.speak_token_id)
        )
        use_end_of_speech = (
            self.add_end_of_speech
            and add_end_of_speech
            and end_with_user_header
            and int(final_state_token_id) == int(self.listen_token_id)
        )
        min_audio_blocks = max(min_text_blocks - 1, 0) if starts_after_speak_decision else min_text_blocks
        if materialize_final_token_block and n_remaining_text_tokens > 0:
            min_audio_blocks += 1
        if n_time_block is None:
            n_time_block = min_audio_blocks
        n_time_block = int(n_time_block)
        assert min_audio_blocks <= n_time_block, "too long answer"
        if require_padding_block:
            assert min_audio_blocks < n_time_block, "short template requires a think padding block after each clause"

        text_idx = initial_text_idx
        used_audio_blocks = 0
        first_text_block = True
        while text_idx < len(answer_ids) or (first_text_block and initial_text_idx > 0):
            if first_text_block and starts_after_speak_decision and add_assistant_header:
                self._short_append_ids(builder, self._short_assistant_header_ids())
            else:
                is_last_time_block = used_audio_blocks == n_time_block - 1
                state_token_id = final_state_token_id if is_last_time_block else self.speak_token_id
                self._short_append_audio_pads(builder)
                self._short_set_next_label(
                    builder,
                    state_token_id,
                    self._short_state_loss_weight(state_token_id),
                )

                if first_text_block:
                    if add_assistant_header:
                        self._short_append_ids(builder, self._short_assistant_header_ids())
                    else:
                        assert initial_context_token_id is not None, "missing initial context token for continued speech"
                        self._short_append_token(builder, initial_context_token_id)
                else:
                    self._short_append_token(builder, answer_ids[text_idx - 1])
                used_audio_blocks += 1

            target_ids = answer_ids[text_idx: text_idx + self.num_text_tokens]
            self._short_append_answer_targets(builder, target_ids, use_tts=use_tts)

            text_idx += self.num_text_tokens
            first_text_block = False

        if materialize_final_token_block and builder["pending_label"] is not None:
            final_token_id = builder["pending_label"]
            is_last_time_block = used_audio_blocks == n_time_block - 1
            state_token_id = final_state_token_id if is_last_time_block else self.speak_token_id
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                state_token_id,
                self._short_state_loss_weight(state_token_id),
            )
            self._short_append_token(builder, final_token_id)
            used_audio_blocks += 1
            if use_end_of_speech and used_audio_blocks == n_time_block - 1:
                self._short_append_end_of_speech(builder)

        while used_audio_blocks < n_time_block:
            is_last_time_block = used_audio_blocks == n_time_block - 1
            is_end_of_speech_block = use_end_of_speech and used_audio_blocks == n_time_block - 2
            state_token_id = final_state_token_id if is_last_time_block else self.speak_token_id
            if builder["suppress_next_think_label"]:
                assert builder["pending_label"] is None, "pending label after <|end_of_speech|>"
                builder["suppress_next_think_label"] = False
            elif builder["pending_label"] is None:
                self._short_set_next_label(builder, self.think_token_id, self.think_loss_weight)
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                state_token_id,
                self._short_state_loss_weight(state_token_id),
            )
            if (
                end_with_user_header
                and is_last_time_block
                and int(state_token_id) == int(self.listen_token_id)
            ):
                self._short_append_ids(builder, self._short_user_header_ids())
            else:
                self._short_append_token(builder, self.think_token_id)
                if is_end_of_speech_block:
                    self._short_append_end_of_speech(builder)
            used_audio_blocks += 1
            if next_initial_token_id is not None and used_audio_blocks == n_time_block:
                if next_initial_use_tts is None:
                    next_initial_use_tts = use_tts
                self._short_mark_last_as_tts(builder, next_initial_use_tts)
                self._short_set_next_label(builder, next_initial_token_id, 1.0)

        return used_audio_blocks

    def _short_append_speak_to_user_blocks(self, builder, n_time_block):
        n_time_block = max(int(n_time_block), 1)
        for block_idx in range(n_time_block):
            is_last_time_block = block_idx == n_time_block - 1
            state_token_id = self.listen_token_id if is_last_time_block else self.speak_token_id
            if builder["pending_label"] is None:
                self._short_set_next_label(builder, self.think_token_id, self.think_loss_weight)
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                state_token_id,
                self._short_state_loss_weight(state_token_id),
            )
            if is_last_time_block:
                self._short_append_ids(builder, self._short_user_header_ids())
            else:
                self._short_append_token(builder, self.think_token_id)

    def _short_v2_append_marker_block(
        self,
        builder,
        marker_token_id,
        next_initial_token_id=None,
        next_initial_use_tts=None,
        end_with_user_header=False,
    ):
        if builder["pending_label"] is not None:
            assert int(builder["pending_label"]) == int(self.speak_token_id), "unexpected pending label before short_v2 marker"
        self._short_append_audio_pads(builder)
        self._short_set_next_label(
            builder,
            self.speak_token_id,
            self._short_state_loss_weight(self.speak_token_id),
        )
        self._short_append_token(
            builder,
            marker_token_id,
            input_type_id=1 if (next_initial_token_id is not None and next_initial_use_tts) else 0,
        )
        used_audio_blocks = 1
        if next_initial_token_id is not None:
            self._short_set_next_label(builder, next_initial_token_id, 1.0)
        elif end_with_user_header:
            self._short_append_user_blocks(
                builder,
                1,
                self.listen_token_id,
                add_user_header=True,
            )
            used_audio_blocks += 1
        return used_audio_blocks

    def _short_v2_append_speak_blocks(
        self,
        builder,
        answer_ids,
        n_time_block=None,
        final_state_token_id=None,
        use_tts=False,
        add_assistant_header=True,
        initial_context_token_id=None,
        materialize_final_token_block=True,
        require_padding_block=False,
        initial_text_idx=0,
        next_initial_token_id=None,
        next_initial_use_tts=None,
        end_with_user_header=False,
        add_end_of_speech=False,
        add_short_v2_markers=True,
    ):
        if torch.is_tensor(answer_ids):
            answer_ids = answer_ids.to(dtype=torch.long)
        else:
            answer_ids = torch.tensor(answer_ids, dtype=torch.long)
        assert len(answer_ids) > 0, "answer is empty"

        def set_next_speak_label():
            self._short_set_next_label(
                builder,
                self.speak_token_id,
                self._short_state_loss_weight(self.speak_token_id),
            )

        def is_text_boundary_token(token_id):
            return int(token_id) in (int(self.clause_sep_token_id), int(self.eot_token_id))

        initial_text_idx = int(initial_text_idx)
        assert 0 <= initial_text_idx <= len(answer_ids), "invalid initial_text_idx"
        add_end_marker = add_short_v2_markers and (
            next_initial_token_id is not None
            or add_end_of_speech
            or end_with_user_header
        )
        end_marker_token_id = None
        if add_end_marker:
            end_marker_token_id = (
                self.end_of_clause_token_id
                if next_initial_token_id is not None
                else self.end_of_speech_token_id
            )
        end_marker_audio_blocks = 0
        if add_end_marker:
            end_marker_audio_blocks = 2 if (next_initial_token_id is None and end_with_user_header) else 1
        user_switch_audio_blocks = 1 if (not add_end_marker and end_with_user_header) else 0
        if next_initial_token_id is not None and next_initial_use_tts is None:
            next_initial_use_tts = use_tts

        starts_after_speak_decision = (
            builder["pending_label"] is not None
            and int(builder["pending_label"]) == int(self.speak_token_id)
        )
        starts_after_clause_marker = (
            initial_text_idx > 0
            and builder["pending_label"] is not None
            and int(builder["pending_label"]) == int(answer_ids[0].item())
        )

        n_remaining_text_tokens = len(answer_ids) - initial_text_idx
        min_text_blocks = math.ceil(n_remaining_text_tokens / self.num_text_tokens)
        if initial_text_idx > 0:
            min_text_blocks = max(min_text_blocks, 1)
        starts_without_audio = starts_after_speak_decision
        min_audio_blocks = max(min_text_blocks - 1, 0) if starts_without_audio else min_text_blocks
        if materialize_final_token_block and n_remaining_text_tokens > 0:
            min_audio_blocks += 1
        min_audio_blocks += end_marker_audio_blocks + user_switch_audio_blocks
        if n_time_block is None:
            n_time_block = min_audio_blocks
        n_time_block = int(n_time_block)
        assert min_audio_blocks <= n_time_block, "too long answer"
        if require_padding_block and add_end_marker:
            assert min_audio_blocks <= n_time_block, "short_v2 requires room for an end marker block"

        text_idx = initial_text_idx
        used_audio_blocks = 0
        first_text_block = True
        while text_idx < len(answer_ids) or (first_text_block and initial_text_idx > 0):
            if first_text_block and starts_after_speak_decision and add_assistant_header:
                self._short_append_ids(builder, self._short_assistant_header_ids())
            elif first_text_block and starts_after_clause_marker:
                assert initial_context_token_id is not None, "missing initial context token for continued speech"
                self._short_append_audio_pads(builder)
                set_next_speak_label()
                self._short_append_token(builder, initial_context_token_id)
                used_audio_blocks += 1
            else:
                self._short_append_audio_pads(builder)
                set_next_speak_label()
                if first_text_block:
                    if add_assistant_header:
                        self._short_append_ids(builder, self._short_assistant_header_ids())
                    else:
                        assert initial_context_token_id is not None, "missing initial context token for continued speech"
                        self._short_append_token(builder, initial_context_token_id)
                else:
                    self._short_append_token(builder, answer_ids[text_idx - 1])
                used_audio_blocks += 1

            target_ids = answer_ids[text_idx: text_idx + self.num_text_tokens]
            self._short_append_answer_targets(builder, target_ids, use_tts=use_tts)

            text_idx += self.num_text_tokens
            first_text_block = False

        if materialize_final_token_block and builder["pending_label"] is not None:
            final_token_id = builder["pending_label"]
            is_boundary = is_text_boundary_token(final_token_id)
            self._short_append_audio_pads(builder)
            set_next_speak_label()
            self._short_append_token(builder, final_token_id)
            used_audio_blocks += 1
            if used_audio_blocks < n_time_block and not is_boundary:
                set_next_speak_label()
        elif builder["pending_label"] is not None:
            self._short_append_audio_pads(builder)
            used_audio_blocks += 1
            if used_audio_blocks < n_time_block:
                set_next_speak_label()

        padding_limit = n_time_block - end_marker_audio_blocks - user_switch_audio_blocks
        assert used_audio_blocks <= padding_limit, "too long answer"
        while used_audio_blocks < padding_limit:
            if builder["pending_label"] is not None:
                assert int(builder["pending_label"]) == int(self.speak_token_id), "unexpected pending label before short_v2 audio padding"
            self._short_append_audio_pads(builder)
            used_audio_blocks += 1
            if used_audio_blocks < n_time_block:
                set_next_speak_label()

        if add_end_marker:
            used_audio_blocks += self._short_v2_append_marker_block(
                builder,
                end_marker_token_id,
                next_initial_token_id=next_initial_token_id,
                next_initial_use_tts=next_initial_use_tts,
                end_with_user_header=end_with_user_header,
            )
        elif end_with_user_header:
            if builder["pending_label"] is not None:
                assert int(builder["pending_label"]) == int(self.speak_token_id), "unexpected pending label before short_v2 user switch"
            self._short_append_audio_pads(builder)
            self._short_set_next_label(
                builder,
                self.listen_token_id,
                self._short_state_loss_weight(self.listen_token_id),
            )
            self._short_append_ids(builder, self._short_user_header_ids())
            used_audio_blocks += 1
        elif next_initial_token_id is not None:
            if next_initial_use_tts:
                self._short_mark_last_as_tts(builder, True)
            self._short_set_next_label(builder, next_initial_token_id, 1.0)
        assert used_audio_blocks == n_time_block, "short_v2 audio block accounting mismatch"

        return used_audio_blocks

    def _short_v2_append_speak_to_user_blocks(self, builder, n_time_block):
        n_time_block = max(int(n_time_block), 1)
        for block_idx in range(n_time_block):
            if builder["pending_label"] is not None:
                assert int(builder["pending_label"]) == int(self.speak_token_id), "unexpected pending label before short_v2 audio padding"
            self._short_append_audio_pads(builder)
            if block_idx == n_time_block - 1:
                self._short_set_next_label(
                    builder,
                    self.listen_token_id,
                    self._short_state_loss_weight(self.listen_token_id),
                )
                self._short_append_ids(builder, self._short_user_header_ids())
                continue
            self._short_set_next_label(
                builder,
                self.speak_token_id,
                self._short_state_loss_weight(self.speak_token_id),
            )

    def _short_v2_validate_state_label_predictors(self, builder):
        state_token_ids = {int(self.listen_token_id), int(self.speak_token_id)}
        audio_pad_token_id = int(self.audio_pad_token_id)
        for idx, label in enumerate(builder["labels"]):
            if int(label) in state_token_ids:
                assert idx > 0 and int(builder["input_ids"][idx - 1]) == audio_pad_token_id, (
                    "short_v2 listen/speak label must be predicted from an audio_pad token"
                )

    def _short_v2_finalize_builder(self, builder):
        assert builder["pending_label"] is None, "short_v2 builder ended with a pending label"
        self._short_v2_validate_state_label_predictors(builder)

        input_ids = torch.tensor(builder["input_ids"], dtype=torch.long)
        input_type_ids = torch.tensor(builder["input_type_ids"], dtype=torch.long)
        labels = torch.tensor(builder["labels"], dtype=torch.long)
        loss_weights = torch.tensor(builder["loss_weights"], dtype=torch.float)
        return input_ids, input_type_ids, labels, loss_weights

    def _short_finalize_builder(self, builder):
        if builder["pending_label"] is not None:
            self._short_append_token(builder, self.think_token_id)

        input_ids = torch.tensor(builder["input_ids"], dtype=torch.long)
        input_type_ids = torch.tensor(builder["input_type_ids"], dtype=torch.long)
        labels = torch.tensor(builder["labels"], dtype=torch.long)
        loss_weights = torch.tensor(builder["loss_weights"], dtype=torch.float)
        return input_ids, input_type_ids, labels, loss_weights

    def _get_latent_source_text(self, item):
        if self.latent_asr:
            latent_text = item.get("Q", "").strip()
            assert len(latent_text) > 0, "Q is empty"
            return latent_text

        reason_text = item["reason"]
        assert len(reason_text) > 0, "reason is empty"
        if self.latent_reason_use_question:
            return f"{item.get('Q', '')} {reason_text}".strip()
        return reason_text

    def _sample_latent_target_token_ids(self, reason_ids, n_latent, pad_token_id):
        """Sample token ids aligned with the latent target construction."""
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

        if self.latent_target_interpolate:
            R = reason_ids.shape[0]
            if self.latent_target_interpolate_actual_count and R <= n_latent:
                raise ValueError(
                    "latent_target_interpolate_actual_count requires "
                    "reason length > n_latent when sampling latent target token ids"
                )
            if R == 1:
                return reason_ids.expand(n_latent).clone()
            if n_latent == 1:
                return _sample_from_group(reason_ids)
            if R > n_latent:
                sampled = []
                for i in range(n_latent):
                    start = int(math.floor(i * R / n_latent))
                    end = int(math.ceil((i + 1) * R / n_latent))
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
            c = math.ceil(R / n_latent)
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

    def __getitem__(self, index):
        while True:
            env_stream = []
            assist_stream = []
            n_time_blocks = []

            env_fbank_features = []
            env_fbank_feature_lens = []
            assist_fbank_features = []
            assist_fbank_feature_lens = []
            n_speech_tokens = []
            tts_features = []
            sent_lens = []

            if self.random_echo:
                echo_ratio = random.choice([0., 0.2, 0.4, 0.6, 0.8, 1.]) # random.uniform(0, 1)
            elif self.random_echo_v2:
                if random.random() < 0.6:
                    echo_ratio = 0.
                else:
                    echo_ratio = random.choice([0.2, 0.4, 0.6, 0.8, 1.])
            else:
                echo_ratio = 1.

            if self.simple_mode:
                echo_ratio = self.simple_mode_echo_ratio

            item = self.data[index]
            task = item["task"]

            if task == "asr" or task == "qa":
                try:
                    text_done = item.get("text_done", True)
                    if self.speech_synthesizer_type == "cosy" and task == "qa":
                        answer_text_input_ids = []
                        for n in range(len(item["sentences"])):
                            sent = item["sentences"][n]
                            if n == len(item["sentences"]) - 1 and text_done:
                                if self.backbone == "llama3":
                                    sent += "<|eot_id|>"
                            sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            answer_text_input_ids.append(sent_tokens["input_ids"][0])
                            sent_lens.append(len(sent_tokens["input_ids"][0]))
                        answer_text_input_ids = torch.cat(answer_text_input_ids, dim=0)
                    else:
                        answer_text = item["text"]
                        assert len(answer_text) > 0, "answer is empty"
                        if text_done:
                            if self.backbone == "llama3":
                                answer_text += "<|eot_id|>"
                        answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                        answer_text_input_ids = answer_text_tokens["input_ids"][0]

                    audio, fs = torchaudio.load(item["path"][0])
                    if fs != 16000:
                        audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                        fs = 16000
                    env_stream.append(audio)
                    assist_stream.append(torch.zeros_like(audio))
                    n_time_block = int((audio.shape[1] / fs) // self.delta) # [Yu] check before release

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>".format(self.prompts[task])
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for _ in range(n_time_block - 1):
                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                            # reason_before_speak: output reason tokens before text reply
                            n_reason_blocks = 0
                            need_reason_bridge = False
                            if self.reason_before_speak and "reason" in item:
                                reason_text = item["reason"]
                                if len(reason_text) > 0:
                                    if self.add_eor_token:
                                        reason_text += "<|end_of_reasoning|>"
                                    reason_text_tokens = self.tokenizer(reason_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    reason_text_input_ids_rbs = reason_text_tokens["input_ids"][0]
                                    n_reason_blocks = math.ceil(len(reason_text_input_ids_rbs) / self.num_reason_tokens)

                                    reason_text_idx = 0
                                    for r_block in range(n_reason_blocks):
                                        if r_block == 0:
                                            cur_text = "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                        # input: first block appends K_r-1 reason tokens (like text_idx==0);
                                        # subsequent blocks append K_r tokens with overlap
                                        cur_reason_input = reason_text_input_ids_rbs[max(reason_text_idx-1, 0): reason_text_idx + self.num_reason_tokens - 1]
                                        cur_reason_labels = reason_text_input_ids_rbs[reason_text_idx: reason_text_idx + self.num_reason_tokens]
                                        cur_input_ids = torch.cat((cur_text_input_ids, cur_reason_input))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))

                                        # labels
                                        if r_block == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), cur_reason_labels))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), cur_reason_labels))
                                        else:
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), cur_reason_labels))
                                        labels = torch.cat((labels, cur_labels))

                                        # loss weights
                                        if r_block == 0:
                                            if self.diff_shift:
                                                cur_loss_weights = torch.cat((torch.ones(2).float() * self.shift_loss_weight, torch.ones(len(cur_text_input_ids) - 2).float(), torch.ones(len(cur_reason_labels)).float() * self.reason_loss_weight))
                                            else:
                                                cur_loss_weights = torch.cat((torch.ones(1).float() * self.shift_loss_weight, torch.ones(len(cur_text_input_ids) - 1).float(), torch.ones(len(cur_reason_labels)).float() * self.reason_loss_weight))
                                        else:
                                            cur_loss_weights = torch.cat((torch.ones(self.num_audio_embs).float(), torch.ones(len(cur_reason_labels)).float() * self.reason_loss_weight))
                                        loss_weights = torch.cat((loss_weights, cur_loss_weights))

                                        reason_text_idx += self.num_reason_tokens

                                    # Handle reason-to-answer transition
                                    # need_reason_bridge: last input token is NOT reason[-1],
                                    # so first text block must start with reason[-1]
                                    need_reason_bridge = (len(reason_text_input_ids_rbs) % self.num_reason_tokens == 0)
                                    if not need_reason_bridge:
                                        # Last input IS reason[-1]; mark it as type_id=1
                                        # (boundary for audio synthesis, like last header token)
                                        input_type_ids[-1] = 1
                                        # Add extra label = answer[0] so reason[-1] predicts answer[0]
                                        labels = torch.cat((labels, answer_text_input_ids[0:1].to(labels.dtype)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float()))

                            text_idx = 0
                            time_idx = n_reason_blocks
                            while text_idx < len(answer_text_input_ids):
                                if text_idx == 0 and n_reason_blocks > 0:
                                    # After reason blocks: audio_pad prefix, no assistant header
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    if need_reason_bridge:
                                        # Include reason[-1] as first content token + K-1 answer tokens
                                        bridge_token = reason_text_input_ids_rbs[-1:]
                                        ans_slice = answer_text_input_ids[0: self.num_text_tokens - 1]
                                        cur_input_ids = torch.cat((cur_text_input_ids, bridge_token, ans_slice))
                                        # Labels: -100*M + ans[0:K] (with +1 offset: input[M]=reason[-1] -> label[M]=ans[0])
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[0: self.num_text_tokens]))
                                        # input_type_ids: 1 starting from reason[-1] (bridge token)
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        cur_input_type_ids[-(1 + ans_slice.shape[0]):] = 1
                                        text_idx += self.num_text_tokens
                                    else:
                                        # Last input was reason[-1] (already marked type_id=1),
                                        # extra label ans[0] already added
                                        ans_slice = answer_text_input_ids[0: self.num_text_tokens]
                                        cur_input_ids = torch.cat((cur_text_input_ids, ans_slice))
                                        # Labels: -100*M + ans[1:K+1] (with +1 offset: input[M]=ans[0] -> label[M]=ans[1])
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[1: self.num_text_tokens + 1]))
                                        # input_type_ids: 1 for all answer tokens
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        cur_input_type_ids[-ans_slice.shape[0]:] = 1
                                        text_idx += self.num_text_tokens + 1
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    labels = torch.cat((labels, cur_labels))
                                    loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))
                                else:
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    if text_idx == 0:
                                        cur_text = ""
                                        time_idx -= 1
                                        cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if text_idx == 0:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                    else:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    else:
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    labels = torch.cat((labels, cur_labels))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))
                                    text_idx += self.num_text_tokens

                                time_idx += 1

                            if len(input_ids) == len(labels) - 1:
                                cur_text = self.tokenizer.audio_pad_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))
                            else:
                                input_type_ids[-1] = 0
                            attention_mask = torch.ones_like(input_ids)

                    elif self.template == "short":
                        if self.backbone == "llama3":
                            assert n_time_block > 1, "short template requires n_time_block > 1 for the listening stage"
                            builder = self._short_new_builder()
                            self._short_append_initial_user_blocks(
                                builder,
                                n_time_block,
                                self.speak_token_id,
                            )
                            self._short_append_speak_blocks(
                                builder,
                                answer_text_input_ids,
                                final_state_token_id=self.speak_token_id,
                                use_tts=False,
                            )
                            input_ids, input_type_ids, labels, loss_weights = self._short_finalize_builder(builder)
                            attention_mask = torch.ones_like(input_ids)
                            sent_lens = []
                            tts_features = []

                    elif self.template == "short_v2":
                        if self.backbone == "llama3":
                            assert n_time_block > 1, "short_v2 template requires n_time_block > 1 for the listening stage"
                            builder = self._short_new_builder()
                            self._short_append_initial_user_blocks(
                                builder,
                                n_time_block,
                                self.speak_token_id,
                            )

                            if self.add_assist_stream:
                                if self.speech_synthesizer_type == "cosy":
                                    if self.num_text_tokens == 2:
                                        env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                                    else:
                                        env_stream.append(torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)))
                                    assist_stream.append(env_stream[-1])

                                for path in item["path_a"]:
                                    audio, fs = torchaudio.load(path)
                                    if fs != 16000:
                                        audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                        fs = 16000
                                    env_stream.append(audio * echo_ratio)
                                    assist_stream.append(audio)

                                    if self.speech_synthesizer_type == "cosy" and task == "qa":
                                        codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", path.replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                        if os.path.exists(codec_name):
                                            cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                        else:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            torch.save(cosy_speech_token, codec_name)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                assert len(sent_lens) == len(tts_features)
                                speak_time_blocks = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - n_time_block
                                self._short_v2_append_speak_blocks(
                                    builder,
                                    answer_text_input_ids,
                                    n_time_block=speak_time_blocks,
                                    use_tts=self.speech_synthesizer_type == "cosy" and task == "qa",
                                    add_end_of_speech=True,
                                    end_with_user_header=True,
                                )
                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                            else:
                                self._short_v2_append_speak_blocks(
                                    builder,
                                    answer_text_input_ids,
                                    use_tts=False,
                                    add_end_of_speech=False,
                                    end_with_user_header=False,
                                )
                                sent_lens = []
                                tts_features = []

                            input_ids, input_type_ids, labels, loss_weights = self._short_v2_finalize_builder(builder)
                            attention_mask = torch.ones_like(input_ids)

                    if self.template == "short" or (self.template == "short_v2" and not self.add_assist_stream):
                        pad_len = max(fs * 120 - int(sum([w.shape[1] for w in env_stream])), 0)
                        env_stream.append(torch.zeros(1, pad_len))
                        assist_stream.append(torch.zeros(1, pad_len))
                    elif self.template == "short_v2":
                        pass
                    elif self.add_assist_stream:
                        if self.speech_synthesizer_type == "cosy":
                            if self.num_text_tokens == 2:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                            else:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)))
                            assist_stream.append(env_stream[-1])

                        # Pad zero audio for reason blocks
                        if n_reason_blocks > 0:
                            reason_silence_len = int(n_reason_blocks * self.delta * fs)
                            env_stream.append(torch.zeros(1, reason_silence_len))
                            assist_stream.append(torch.zeros(1, reason_silence_len))

                        for path in item["path_a"]:
                            audio, fs = torchaudio.load(path)
                            if fs != 16000:
                                audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                fs = 16000
                            env_stream.append(audio * echo_ratio)
                            assist_stream.append(audio)

                            if self.speech_synthesizer_type == "cosy" and task == "qa":
                                # [Yu] check before release
                                codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", path.replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                if os.path.exists(codec_name):
                                    cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                else:
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                    torch.save(cosy_speech_token, codec_name)
                                tts_features.append(
                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                )

                        assert len(sent_lens) == len(tts_features)

                        if self.template == "default":
                            if self.backbone == "llama3":
                                n_time_block = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - n_time_block

                                n_used_time_block = time_idx
                                assert n_used_time_block < n_time_block, "too long answer"

                                input_ids = input_ids[:-1]
                                input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    is_final_speak_block = time_idx == n_time_block - 1
                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|end_of_speech|>" + self.tokenizer.think_token
                                    else:
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * (self.num_audio_embs + 1) + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    elif is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                    else:
                        env_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in env_stream]))))
                        assist_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in assist_stream]))))
                    env_stream = torch.cat(env_stream, dim=1)
                    assist_stream = torch.cat(assist_stream, dim=1)
                    assert env_stream.shape[1] / fs < self.max_audio_len, "too long audio"
                    assert math.ceil((input_ids == self.audio_pad_token_id).sum() / self.num_audio_embs) < env_stream.shape[1] / fs / self.delta - 10, "too long answer"
                    assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                        env_stream_np = env_stream.squeeze().numpy()
                        noise_idx = random.randint(0, len(noisefilenames) - 1)
                        if random.random() < 0.6:
                            if random.random() < 0.5:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                            else:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                        else:
                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                        env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                    if self.lhotse_fbank:
                        env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                        assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                    else:
                        env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                        assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                    env_fbank_feature_len = env_fbank_feature.size(0)
                    assist_fbank_feature_len = assist_fbank_feature.size(0)

                    env_fbank_features.append(env_fbank_feature)
                    assist_fbank_features.append(assist_fbank_feature)
                    env_fbank_feature_lens.append(env_fbank_feature_len)
                    assist_fbank_feature_lens.append(assist_fbank_feature_len)

                    n_speech_tokens.append(
                        (input_ids == self.audio_pad_token_id).sum().item()
                    )

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "clause_qa":
                try:
                    assert self.add_assist_stream, "clause_qa requires add_assist_stream=True"

                    need_clause_qa_reason = item.get("need_reason", True)
                    use_clause_qa_reason = need_clause_qa_reason and not self.disable_clause_qa_reason
                    use_reason_level_head = self.add_reason_level_head and use_clause_qa_reason
                    if self.template in ("short", "short_v2"):
                        use_reason_level_head = False
                    if use_clause_qa_reason:
                        reason_text = item["reference"]
                        assert len(reason_text) > 0, "reason is empty"
                        reason_level = item.get("level", None)
                        assert reason_level in (None, "high"), "unsupported reason level"
                        assert self.num_reason_tokens > 0, "num_reason_tokens must be positive"
                    else:
                        reason_text = ""
                        reason_level = None
                    if use_reason_level_head:
                        reason_level_label = 1 if reason_level == "high" else 0
                        reason_level_token = self.tokenizer.reason_level_high_token if reason_level == "high" else self.tokenizer.reason_level_none_token
                    answer_sentences = []
                    answer_paths = []
                    if use_clause_qa_reason and reason_level == "high":
                        answer_sentences.append(item["filter_sentence"])
                        answer_paths.append(item["path_f"])
                    answer_sentences.extend(item["sentences"])
                    answer_paths.extend(item["path_a"])

                    answer_text_input_ids = []
                    for n in range(len(answer_sentences)):
                        sent = answer_sentences[n]
                        if n < len(answer_sentences) - 1 and self.add_clause_sep_token:
                            sent += self.tokenizer.clause_sep_token
                        if n == len(answer_sentences) - 1:
                            if self.backbone == "llama3":
                                sent += "<|eot_id|>"
                        sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                        answer_text_input_ids.append(sent_tokens["input_ids"][0])
                        sent_lens.append(len(sent_tokens["input_ids"][0]))

                    audio, fs = torchaudio.load(item["path"][0])
                    if fs != 16000:
                        audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                        fs = 16000
                    env_stream.append(audio)
                    assist_stream.append(torch.zeros_like(audio))
                    n_time_block = int((audio.shape[1] / fs) // self.delta) # [Yu] check before release

                    if self.template == "default":
                        if self.backbone == "llama3":
                            begin_of_reason_token = self.tokenizer("<|reserved_special_token_0|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                            end_of_reason_token = self.tokenizer("<|reserved_special_token_1|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                            if use_clause_qa_reason:
                                reason_text_tokens = self.tokenizer(reason_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                reason_text_input_ids = reason_text_tokens["input_ids"][0]
                            else:
                                reason_text_input_ids = torch.tensor([], dtype=torch.long)
                            reason_text_idx = 0
                            reason_start_time_block = math.ceil(random.uniform(0.5, 0.6) / self.delta)
                            speak_time_idx = 0
                            reason_level_position = None
                            if use_reason_level_head:
                                reason_level_token_ids = self.tokenizer(reason_level_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                assert len(reason_level_token_ids) == 1, "reason level token should be a single token"

                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>".format(self.prompts[task])
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            def _build_reason_tokens(clause_idx):
                                nonlocal reason_text_idx
                                if reason_text_idx >= len(reason_text_input_ids):
                                    empty_ids = torch.tensor([], dtype=reason_text_input_ids.dtype)
                                    empty_weights = torch.tensor([], dtype=torch.float)
                                    return empty_ids, empty_ids.to(labels.dtype), empty_weights
                                if reason_level == "high":
                                    if clause_idx == 0:
                                        empty_ids = torch.tensor([], dtype=reason_text_input_ids.dtype)
                                        empty_weights = torch.tensor([], dtype=torch.float)
                                        return empty_ids, empty_ids.to(labels.dtype), empty_weights
                                elif speak_time_idx < reason_start_time_block:
                                    empty_ids = torch.tensor([], dtype=reason_text_input_ids.dtype)
                                    empty_weights = torch.tensor([], dtype=torch.float)
                                    return empty_ids, empty_ids.to(labels.dtype), empty_weights

                                cur_reason_text_ids = reason_text_input_ids[reason_text_idx: reason_text_idx + self.num_reason_tokens]
                                cur_reason_tokens = torch.cat((begin_of_reason_token, cur_reason_text_ids, end_of_reason_token))
                                r_len = cur_reason_text_ids.shape[0]
                                if self.reason_loss_weight > 0 and r_len > 0:
                                    cur_reason_labels = torch.cat((
                                        cur_reason_text_ids.to(labels.dtype),
                                        torch.full((2,), -100, dtype=labels.dtype),
                                    ))
                                    cur_reason_loss_weights = torch.full((cur_reason_tokens.shape[0],), self.reason_loss_weight)
                                else:
                                    cur_reason_labels = torch.ones_like(cur_reason_tokens) * (-100)
                                    cur_reason_loss_weights = torch.ones(cur_reason_tokens.shape[0]).float()
                                reason_text_idx += self.num_reason_tokens
                                return cur_reason_tokens, cur_reason_labels, cur_reason_loss_weights

                            for _ in range(n_time_block - 1):
                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                            if self.speech_synthesizer_type == "cosy":
                                if self.num_text_tokens == 2:
                                    env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                                else:
                                    env_stream.append(torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)))
                                assist_stream.append(env_stream[-1])

                            assert len(answer_text_input_ids) == len(answer_paths)
                            total_time_block = n_time_block
                            first_clause = True
                            for clause_idx, path in enumerate(answer_paths):
                                last_block_had_reason = False
                                if isinstance(path, list):
                                    path = path[0]
                                audio, fs = torchaudio.load(path)
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                    fs = 16000
                                env_stream.append(audio * echo_ratio)
                                assist_stream.append(audio)

                                if self.speech_synthesizer_type == "cosy":
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                    tts_features.append(
                                        (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                    )

                                cur_n_time_block = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - total_time_block
                                total_time_block += cur_n_time_block
                                cur_answer_text_input_ids = answer_text_input_ids[clause_idx]
                                assert len(cur_answer_text_input_ids) > 0, "answer is empty"

                                text_idx = 0 if first_clause else 1
                                time_idx = 0
                                while text_idx < len(cur_answer_text_input_ids):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    if first_clause and text_idx == 0:
                                        cur_text = ""
                                        time_idx -= 1
                                        cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    has_reason_level_token = use_reason_level_head and first_clause and text_idx == 0
                                    assistant_header_len = len(cur_text_input_ids)
                                    if has_reason_level_token:
                                        reason_level_position = len(input_ids)
                                        cur_text_input_ids = torch.cat((cur_text_input_ids, reason_level_token_ids.to(cur_text_input_ids.dtype)))

                                    cur_reason_tokens, cur_reason_labels, cur_reason_loss_weights = _build_reason_tokens(clause_idx)
                                    answer_input_slice = cur_answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]
                                    answer_label_slice = cur_answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]
                                    is_last_text_block = text_idx + self.num_text_tokens >= len(cur_answer_text_input_ids)
                                    prospective_input_len = len(input_ids) + len(cur_text_input_ids) + len(answer_input_slice) + len(cur_reason_tokens)
                                    prospective_label_len = len(labels) + len(cur_text_input_ids) + len(answer_label_slice) + len(cur_reason_labels)
                                    if (
                                        is_last_text_block
                                        and cur_reason_tokens.shape[0] > 0
                                        and prospective_input_len == prospective_label_len
                                        and answer_input_slice.shape[0] > 0
                                        and answer_input_slice[-1].item() == cur_answer_text_input_ids[-1].item()
                                    ):
                                        answer_input_slice = answer_input_slice[:-1]
                                    last_block_had_reason = cur_reason_tokens.shape[0] > 0
                                    cur_input_ids = torch.cat((cur_text_input_ids, answer_input_slice, cur_reason_tokens))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if len(answer_label_slice) > 0:
                                        if has_reason_level_token:
                                            cur_input_type_ids[assistant_header_len - 1] = 1
                                            n_answer_input_marks = min(answer_input_slice.shape[0], len(answer_label_slice) - 1)
                                            if n_answer_input_marks > 0:
                                                cur_input_type_ids[len(cur_text_input_ids):len(cur_text_input_ids) + n_answer_input_marks] = 1
                                        elif text_idx == 0:
                                            cur_input_type_ids[len(cur_text_input_ids) - 1:len(cur_text_input_ids) - 1 + len(answer_label_slice)] = 1
                                        else:
                                            cur_input_type_ids[len(cur_text_input_ids):len(cur_text_input_ids) + len(answer_label_slice)] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    if text_idx == 0:
                                        if has_reason_level_token:
                                            if self.diff_shift:
                                                cur_text_labels = torch.cat((cur_text_input_ids[:2], torch.full((assistant_header_len - 2,), -100, dtype=labels.dtype)))
                                            else:
                                                cur_text_labels = torch.cat((cur_text_input_ids[:1], torch.full((assistant_header_len - 1,), -100, dtype=labels.dtype)))
                                            cur_labels = torch.cat((
                                                cur_text_labels,
                                                answer_label_slice[:1],
                                                torch.full((1,), -100, dtype=labels.dtype),
                                                answer_label_slice[1:],
                                                cur_reason_labels,
                                            ))
                                        elif self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_label_slice, cur_reason_labels))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_label_slice, cur_reason_labels))
                                    else:
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_label_slice, cur_reason_labels))
                                    labels = torch.cat((labels, cur_labels))
                                    r_tokens_len = cur_reason_tokens.shape[0]
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2 - r_tokens_len).float(), cur_reason_loss_weights))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1 - r_tokens_len).float(), cur_reason_loss_weights))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float(), cur_reason_loss_weights))

                                    text_idx += self.num_text_tokens
                                    speak_time_idx += 1
                                    time_idx += 1

                                n_used_time_block = time_idx
                                assert n_used_time_block < cur_n_time_block, "too long answer"

                                if len(input_ids) == len(labels) - 1:
                                    cur_text = self.tokenizer.audio_pad_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))
                                else:
                                    assert not last_block_had_reason
                                    input_type_ids[-1] = 0

                                input_ids = input_ids[:-1]
                                input_type_ids = input_type_ids[:-1]
                                audio_pad_tokens = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                last_answer_token = cur_answer_text_input_ids[-1:].to(input_ids.dtype)
                                for time_idx in range(n_used_time_block, cur_n_time_block):
                                    is_final_speak_block = clause_idx == len(answer_paths) - 1 and time_idx == cur_n_time_block - 1
                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|end_of_speech|>" + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    elif time_idx == n_used_time_block:
                                        cur_text_input_ids = torch.cat((audio_pad_tokens, last_answer_token))
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    if is_final_speak_block:
                                        cur_reason_tokens = torch.tensor([], dtype=cur_text_input_ids.dtype)
                                        cur_reason_labels = torch.tensor([], dtype=labels.dtype)
                                        cur_reason_loss_weights = torch.tensor([], dtype=torch.float)
                                    else:
                                        cur_reason_tokens, cur_reason_labels, cur_reason_loss_weights = _build_reason_tokens(clause_idx)
                                    last_block_had_reason = cur_reason_tokens.shape[0] > 0
                                    cur_input_ids = torch.cat((cur_text_input_ids, cur_reason_tokens))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if clause_idx < len(answer_paths) - 1 and time_idx == cur_n_time_block - 1:
                                        cur_input_type_ids[len(cur_text_input_ids) - 1] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    r_tokens_len = cur_reason_tokens.shape[0]

                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * (self.num_audio_embs + 1) + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        cur_labels = torch.cat((cur_labels, cur_reason_labels))
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float() * self.shift_loss_weight, cur_reason_loss_weights))
                                    elif is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        cur_labels = torch.cat((cur_labels, cur_reason_labels))
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float() * self.shift_loss_weight, cur_reason_loss_weights))
                                    elif clause_idx < len(answer_paths) - 1 and time_idx == cur_n_time_block - 1:
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[clause_idx + 1][:1].to(labels.dtype), cur_reason_labels))
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float(), cur_reason_loss_weights))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        cur_labels = torch.cat((cur_labels, cur_reason_labels))
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float() * self.think_loss_weight, cur_reason_loss_weights))

                                    speak_time_idx += 1

                                first_clause = False

                            if self.speech_synthesizer_type == "cosy":
                                assert len(sent_lens) == len(tts_features)

                            assert reason_text_idx >= len(reason_text_input_ids), "reasoning text too long"
                            if use_reason_level_head:
                                assert reason_level_position is not None, "missing reason level position"

                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            cur_text_input_ids = cur_text_tokens["input_ids"][0]
                            input_ids = torch.cat((input_ids, cur_text_input_ids))
                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                            if self.diff_shift:
                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                cur_labels[:self.num_audio_embs] = -100
                                cur_labels[-3:] = -100
                                loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                            else:
                                cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                            labels = torch.cat((labels, cur_labels))

                            env_stream.append(torch.zeros(1, fs * 5))
                            assist_stream.append(torch.zeros(1, fs * 5))

                    elif self.template in ("short", "short_v2"):
                        if self.backbone == "llama3":
                            assert n_time_block > 1, f"{self.template} template requires n_time_block > 1 for the listening stage"
                            builder = self._short_new_builder()
                            self._short_append_initial_user_blocks(
                                builder,
                                n_time_block,
                                self.speak_token_id,
                            )

                            if self.speech_synthesizer_type == "cosy":
                                if self.num_text_tokens == 2:
                                    env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                                else:
                                    env_stream.append(torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)))
                                assist_stream.append(env_stream[-1])

                            assert len(answer_text_input_ids) == len(answer_paths)
                            total_time_block = n_time_block
                            for clause_idx, path in enumerate(answer_paths):
                                if isinstance(path, list):
                                    path = path[0]
                                audio, fs = torchaudio.load(path)
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                    fs = 16000
                                env_stream.append(audio * echo_ratio)
                                assist_stream.append(audio)

                                if self.speech_synthesizer_type == "cosy":
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                    tts_features.append(
                                        (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                    )

                                cur_n_time_block = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - total_time_block
                                total_time_block += cur_n_time_block
                                cur_answer_ids = answer_text_input_ids[clause_idx]
                                next_initial_token_id = None
                                if clause_idx < len(answer_paths) - 1:
                                    next_initial_token_id = answer_text_input_ids[clause_idx + 1][0]
                                if self.template == "short_v2":
                                    self._short_v2_append_speak_blocks(
                                        builder,
                                        cur_answer_ids,
                                        n_time_block=cur_n_time_block,
                                        use_tts=self.speech_synthesizer_type == "cosy",
                                        add_assistant_header=clause_idx == 0,
                                        initial_context_token_id=cur_answer_ids[0] if clause_idx > 0 else None,
                                        materialize_final_token_block=True,
                                        require_padding_block=True,
                                        initial_text_idx=1 if clause_idx > 0 else 0,
                                        next_initial_token_id=next_initial_token_id,
                                        end_with_user_header=clause_idx == len(answer_paths) - 1,
                                        add_end_of_speech=clause_idx == len(answer_paths) - 1,
                                    )
                                else:
                                    self._short_append_speak_blocks(
                                        builder,
                                        cur_answer_ids,
                                        n_time_block=cur_n_time_block,
                                        final_state_token_id=self.listen_token_id if clause_idx == len(answer_paths) - 1 else self.speak_token_id,
                                        use_tts=self.speech_synthesizer_type == "cosy",
                                        add_assistant_header=clause_idx == 0,
                                        initial_context_token_id=cur_answer_ids[0] if clause_idx > 0 else None,
                                        materialize_final_token_block=True,
                                        require_padding_block=True,
                                        initial_text_idx=1 if clause_idx > 0 else 0,
                                        next_initial_token_id=next_initial_token_id,
                                        end_with_user_header=clause_idx == len(answer_paths) - 1,
                                        add_end_of_speech=clause_idx == len(answer_paths) - 1,
                                    )

                            if self.speech_synthesizer_type == "cosy":
                                assert len(sent_lens) == len(tts_features)

                            if self.template == "short_v2":
                                input_ids, input_type_ids, labels, loss_weights = self._short_v2_finalize_builder(builder)
                            else:
                                input_ids, input_type_ids, labels, loss_weights = self._short_finalize_builder(builder)
                            if self.speech_synthesizer_type == "cosy":
                                assert int((input_type_ids == 1).sum().item()) == sum(sent_lens)
                            attention_mask = torch.ones_like(input_ids)

                            env_stream.append(torch.zeros(1, fs * 5))
                            assist_stream.append(torch.zeros(1, fs * 5))

                    env_stream = torch.cat(env_stream, dim=1)
                    assist_stream = torch.cat(assist_stream, dim=1)
                    assert env_stream.shape[1] / fs < self.max_audio_len, "too long audio"
                    assert math.ceil((input_ids == self.audio_pad_token_id).sum() / self.num_audio_embs) < env_stream.shape[1] / fs / self.delta - 10, "too long audio"
                    assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                        env_stream_np = env_stream.squeeze().numpy()
                        noise_idx = random.randint(0, len(noisefilenames) - 1)
                        if random.random() < 0.6:
                            if random.random() < 0.5:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                            else:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                        else:
                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                        env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                    if self.lhotse_fbank:
                        env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                        assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                    else:
                        env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                        assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                    env_fbank_feature_len = env_fbank_feature.size(0)
                    assist_fbank_feature_len = assist_fbank_feature.size(0)

                    env_fbank_features.append(env_fbank_feature)
                    assist_fbank_features.append(assist_fbank_feature)
                    env_fbank_feature_lens.append(env_fbank_feature_len)
                    assist_fbank_feature_lens.append(assist_fbank_feature_len)

                    n_speech_tokens.append(
                        (input_ids == self.audio_pad_token_id).sum().item()
                    )

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len
                    if use_reason_level_head:
                        sample["reason_level_label"] = reason_level_label
                        sample["reason_level_position"] = reason_level_position

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "conv":
                try:
                    total_speech_tokens = 0

                    barge_in = item.get("barge_in", False)
                    conv = item["text"]
                    if barge_in:
                        start_idx = 0
                        end_idx = len(conv)
                    elif self.flexible_conv:
                        start_idx = random.choice([0, 1])
                        end_idx = len(conv)
                    else:
                        start_idx = random.choice([0, 2])
                        end_idx = min(start_idx + 8, len(conv))
                    user_spk = conv[start_idx]["spk"]
                    assist_spk = "B" if user_spk == "A" else "A"

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            topic_shifted = False
                            topic_shift_start_n = None
                            active_conv = conv
                            current_item_id = item.get("id")
                            can_sim_topic_shift = (
                                self.sim_topic_shift > 0.0
                                and not barge_in
                                and current_item_id is not None
                                and len(self.sim_topic_shift_data) > 1
                            )
                            for n in range(start_idx, end_idx):
                                active_idx = n if not topic_shifted else n - topic_shift_start_n
                                if active_idx >= len(active_conv):
                                    break

                                turn = active_conv[active_idx]
                                if (
                                    can_sim_topic_shift
                                    and not topic_shifted
                                    and n != start_idx
                                    and turn["spk"] == user_spk
                                    and random.random() < self.sim_topic_shift
                                ):
                                    shift_item = self._sample_topic_shift_item(current_item_id)
                                    if shift_item is not None:
                                        active_conv = shift_item["text"]
                                        topic_shifted = True
                                        topic_shift_start_n = n
                                        active_idx = 0
                                        if len(active_conv) == 0:
                                            break
                                        turn = active_conv[active_idx]
                                        user_spk = turn["spk"]
                                        assist_spk = "B" if user_spk == "A" else "A"

                                role_idx = active_idx if topic_shifted else n - start_idx
                                audio, fs = torchaudio.load(turn["path"])
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                    fs = 16000
                                audio = audio[:1].contiguous()

                                if role_idx % 2 == 0:
                                    assert turn["spk"] == user_spk, "user spk not match"
                                else:
                                    assert turn["spk"] == assist_spk, "assist spk not match"

                                if turn["spk"] == user_spk:
                                    if active_idx == len(active_conv) - 1:
                                        break

                                    n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio)
                                    assist_stream.append(torch.zeros_like(audio))

                                    for _ in range(n_time_block - 1):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                        labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                else:
                                    assert len(turn["text"]) > 0, "empty text"
                                    answer_text = turn["text"] + "<|eot_id|>"
                                    answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                    if self.speech_synthesizer_type == "cosy":
                                        # [Yu] check before release
                                        codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", turn["path"].replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                        if os.path.exists(codec_name):
                                            cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                        else:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            torch.save(cosy_speech_token, codec_name)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                        if self.num_text_tokens == 2:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                            )
                                        else:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                            )

                                        sent_lens.append(len(answer_text_input_ids))

                                    if barge_in and active_idx == len(active_conv) - 1:
                                        if random.random() < self.barge_in_ratio:
                                            if random.random() < 5 / 11:
                                                if random.random() < 0.5:
                                                    barge_in_spk = item["speaker_A"] if user_spk == "A" else item["speaker_B"]
                                                else:
                                                    barge_in_spk = random.choice(sorted(list(self.context_independent_barge_in_data.keys())))
                                                    while barge_in_spk == item["speaker_A"] or barge_in_spk == item["speaker_B"]:
                                                        barge_in_spk = random.choice(sorted(list(self.context_independent_barge_in_data.keys())))
                                                barge_in_path = random.choice(self.context_independent_barge_in_data[barge_in_spk])["path"]
                                                barge_in_audio, _ = torchaudio.load(barge_in_path)

                                                barge_in_type = "context_independent"
                                            else:
                                                if random.random() < 0.5:
                                                    barge_in_audio, _ = torchaudio.load(turn["barge_in_path"])
                                                else:
                                                    barge_in_audio, _ = torchaudio.load(turn["barge_in_path2"])

                                                barge_in_type = "context_dependent"

                                            barge_in_audio = barge_in_audio[:1].contiguous()

                                            if barge_in_audio.shape[1] + 2 * fs <= audio.shape[1]:
                                                barge_in_time = random.random() * (audio.shape[1] - barge_in_audio.shape[1] - 2 * fs) / fs + 1
                                                barge_in_audio = torch.cat((torch.zeros(1, int(barge_in_time * fs)), barge_in_audio), dim=1)

                                                n_time_block = math.floor((barge_in_audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                                if not self.turn_wise_encode:
                                                    # barge_in_shape = min(audio.shape[1], barge_in_audio.shape[1] + int(self.delta * 2 * fs))
                                                    barge_in_shape = min(audio.shape[1], barge_in_audio.shape[1] + int(0.5 * fs))
                                                else:
                                                    barge_in_shape = audio.shape[1]
                                                barge_in_audio = torch.cat((barge_in_audio, torch.zeros(1, audio.shape[1] - barge_in_audio.shape[1])), dim=1)
                                                env_stream.append((audio * echo_ratio + barge_in_audio)[:, :barge_in_shape])
                                                assist_stream.append(audio[:, :barge_in_shape])
                                            else:
                                                n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                                env_stream.append(audio * echo_ratio)
                                                assist_stream.append(audio)

                                                barge_in_type = "none"
                                        else:
                                            random_number = random.random()
                                            if random_number < 11 / 14:
                                                if random_number < 5 / 14:
                                                    barge_in_spk = item["speaker_A"] if user_spk == "A" else item["speaker_B"]
                                                    barge_in_path = random.choice(self.backchanneling_data[barge_in_spk])["path"]
                                                    barge_in_audio, _ = torchaudio.load(barge_in_path)
                                                else:
                                                    barge_in_audio, _ = torchaudio.load(turn["other_path2"])
                                                barge_in_audio = barge_in_audio[:1].contiguous()

                                                assert barge_in_audio.shape[1] + 2 * fs <= audio.shape[1], "too long false barge in audio"
                                                barge_in_time = random.random() * (audio.shape[1] - barge_in_audio.shape[1] - 2 * fs) / fs + 1

                                                barge_in_audio = torch.cat((torch.zeros(1, int(barge_in_time * fs)), barge_in_audio), dim=1)
                                                barge_in_audio = torch.cat((barge_in_audio, torch.zeros(1, audio.shape[1] - barge_in_audio.shape[1])), dim=1)

                                                n_time_block = math.floor((barge_in_audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                                env_stream.append(audio * echo_ratio + barge_in_audio)
                                                assist_stream.append(audio)
                                            else:
                                                n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                                env_stream.append(audio * echo_ratio)
                                                assist_stream.append(audio)

                                            barge_in_type = "none"
                                    else:
                                        if self.turn_wise_encode:
                                            n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                        else:
                                            n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                        env_stream.append(audio * echo_ratio)
                                        assist_stream.append(audio)

                                    n_time_blocks.append(n_time_block)

                                    text_idx = 0
                                    time_idx = 0
                                    while text_idx < len(answer_text_input_ids):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if text_idx == 0:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                        else:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        labels = torch.cat((labels, cur_labels))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    n_used_time_block = time_idx
                                    assert n_used_time_block < n_time_block, "too long answer"

                                    if len(input_ids) == len(labels):
                                        input_ids = input_ids[:-1]
                                        input_type_ids = input_type_ids[:-1]

                                    for time_idx in range(n_used_time_block, n_time_block):
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if time_idx == n_time_block - 1:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    if self.turn_wise_encode:
                                        if not (barge_in and active_idx == len(active_conv) - 1 and barge_in_type != "none"):
                                            env_stream.append(torch.zeros(1, fs * 5))
                                            assist_stream.append(torch.zeros(1, fs * 5))
                                        env_stream = torch.cat(env_stream, dim=1)
                                        assist_stream = torch.cat(assist_stream, dim=1)

                                        if self.lhotse_fbank:
                                            env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                            assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                        else:
                                            env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                            assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                        env_fbank_feature_len = env_fbank_feature.size(0)
                                        assist_fbank_feature_len = assist_fbank_feature.size(0)

                                        env_fbank_features.append(env_fbank_feature)
                                        assist_fbank_features.append(assist_fbank_feature)
                                        env_fbank_feature_lens.append(env_fbank_feature_len)
                                        assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                        cur_n_speech_tokens = (input_ids == self.audio_pad_token_id).sum().item() - total_speech_tokens
                                        n_speech_tokens.append(cur_n_speech_tokens)
                                        total_speech_tokens = (input_ids == self.audio_pad_token_id).sum().item()

                                        env_stream = []
                                        assist_stream = []
                                        n_time_blocks = []
                                    
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.diff_shift:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:self.num_audio_embs] = -100
                                        cur_labels[-3:] = -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                    labels = torch.cat((labels, cur_labels))

                                    if (not self.flexible_conv and sum(n_speech_tokens) / self.num_audio_embs * self.delta > 140) or (self.flexible_conv and sum(n_speech_tokens) / self.num_audio_embs * self.delta > self.max_audio_len - 10):
                                        break

                                    if barge_in and active_idx == len(active_conv) - 1 and barge_in_type != "none" and "barge_in_ans_path" in turn:
                                        if barge_in_type == "context_independent":
                                            if random.random() < 0.5:
                                                cont_barge_in_audio, _ = torchaudio.load(turn["barge_in_path"])
                                            else:
                                                cont_barge_in_audio, _ = torchaudio.load(turn["barge_in_path2"])
                                            cont_barge_in_audio = cont_barge_in_audio[:1].contiguous()

                                            cont_barge_in_audio = torch.cat((torch.zeros(1, int(1 * fs)), cont_barge_in_audio), dim=1)
                                        elif barge_in_type == "context_dependent":
                                            cont_barge_in_audio = torch.zeros(1, int(0.5 * fs))

                                        env_stream.append(cont_barge_in_audio)
                                        assist_stream.append(torch.zeros_like(cont_barge_in_audio))

                                        # n_time_block = math.ceil(cont_barge_in_audio.shape[1] / fs / self.delta)
                                        n_time_block = math.ceil(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                        n_time_blocks.append(n_time_block)
                                        for _ in range(n_time_block - 1):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                            labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                        assert len(turn["barge_in_ans"]) > 0, "empty barge in answer text"
                                        answer_text = turn["barge_in_ans"] + "<|eot_id|>"
                                        answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        answer_text_input_ids = answer_text_tokens["input_ids"][0]
                                        
                                        barge_in_ans_audio, _ = torchaudio.load(turn["barge_in_ans_path"])
                                        barge_in_ans_audio = barge_in_ans_audio[:1].contiguous()

                                        if self.speech_synthesizer_type == "cosy":
                                            # [Yu] check before release
                                            codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", turn["barge_in_ans_path"].replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                            if os.path.exists(codec_name):
                                                cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                            else:
                                                cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(barge_in_ans_audio, cpu=True)
                                                torch.save(cosy_speech_token, codec_name)
                                            tts_features.append(
                                                (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                            )

                                            if self.num_text_tokens == 2:
                                                barge_in_ans_audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), barge_in_ans_audio), dim=1
                                                )
                                            else:
                                                barge_in_ans_audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), barge_in_ans_audio), dim=1
                                                )

                                            sent_lens.append(len(answer_text_input_ids))

                                        n_time_block = math.floor((barge_in_ans_audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                        env_stream.append(barge_in_ans_audio * echo_ratio)
                                        assist_stream.append(barge_in_ans_audio)

                                        text_idx = 0
                                        time_idx = 0
                                        while text_idx < len(answer_text_input_ids):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                            if text_idx == 0:
                                                cur_text = ""
                                                time_idx -= 1
                                                cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                            cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                            input_ids = torch.cat((input_ids, cur_input_ids))
                                            cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                            if text_idx == 0:
                                                cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                            else:
                                                cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                            input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                                else:
                                                    cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            labels = torch.cat((labels, cur_labels))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                                else:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                            text_idx += self.num_text_tokens
                                            time_idx += 1

                                        n_used_time_block = time_idx
                                        assert n_used_time_block < n_time_block, "too long answer"

                                        if len(input_ids) == len(labels):
                                            input_ids = input_ids[:-1]
                                            input_type_ids = input_type_ids[:-1]

                                        for time_idx in range(n_used_time_block, n_time_block):
                                            if time_idx == n_used_time_block:
                                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                            else:
                                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                            input_ids = torch.cat((input_ids, cur_text_input_ids))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                            if time_idx == n_time_block - 1:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                            else:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                        if self.turn_wise_encode:
                                            env_stream.append(torch.zeros(1, fs * 5))
                                            assist_stream.append(torch.zeros(1, fs * 5))
                                            env_stream = torch.cat(env_stream, dim=1)
                                            assist_stream = torch.cat(assist_stream, dim=1)

                                            if self.lhotse_fbank:
                                                env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                                assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                            else:
                                                env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                                assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                            env_fbank_feature_len = env_fbank_feature.size(0)
                                            assist_fbank_feature_len = assist_fbank_feature.size(0)

                                            env_fbank_features.append(env_fbank_feature)
                                            assist_fbank_features.append(assist_fbank_feature)
                                            env_fbank_feature_lens.append(env_fbank_feature_len)
                                            assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                            cur_n_speech_tokens = (input_ids == self.audio_pad_token_id).sum().item() - total_speech_tokens
                                            n_speech_tokens.append(cur_n_speech_tokens)
                                            total_speech_tokens = (input_ids == self.audio_pad_token_id).sum().item()

                                            env_stream = []
                                            assist_stream = []
                                            n_time_blocks = []

                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if self.diff_shift:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:self.num_audio_embs] = -100
                                            cur_labels[-3:] = -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                        labels = torch.cat((labels, cur_labels))

                            if not self.turn_wise_encode:
                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                                env_stream = torch.cat(env_stream, dim=1)
                                assist_stream = torch.cat(assist_stream, dim=1)

                                if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                    env_stream_np = env_stream.squeeze().numpy()
                                    noise_idx = random.randint(0, len(noisefilenames) - 1)
                                    if random.random() < 0.6:
                                        if random.random() < 0.5:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                        else:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                    env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                                if self.lhotse_fbank:
                                    env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                    assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                else:
                                    env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                    assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                env_fbank_feature_len = env_fbank_feature.size(0)
                                assist_fbank_feature_len = assist_fbank_feature.size(0)

                                env_fbank_features.append(env_fbank_feature)
                                assist_fbank_features.append(assist_fbank_feature)
                                env_fbank_feature_lens.append(env_fbank_feature_len)
                                assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                n_speech_tokens.append(
                                    (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                                )

                                env_stream = []
                                assist_stream = []
                                n_time_blocks = []
                            
                            attention_mask = torch.ones_like(input_ids)

                            n_speech_tokens[-1] += self.num_audio_embs

                            if self.flexible_conv:
                                assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < self.max_audio_len, "too long audio"
                            else:
                                assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < 150, "too long audio"
                            assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "real_conv":
                try:
                    total_speech_tokens = 0

                    user_spk = "A" if random.random() < 0.5 else "B"
                    assist_spk = "B" if user_spk == "A" else "A"

                    max_start_idx = len(item[user_spk]) - 1
                    for n in range(len(item[user_spk])):
                        if item[user_spk][-1]["end"] - item[user_spk][n]["start"] < self.max_audio_len:
                            max_start_idx = n
                            break
                    start_idx = random.randint(0, max_start_idx)
                    user_sents = []
                    for n in range(start_idx, len(item[user_spk])):
                        if n == start_idx:
                            start_time = item[user_spk][n]["start"]
                            end_time = item[user_spk][n]["end"]
                        else:
                            if item[user_spk][n]["end"] - start_time > 100:
                                break
                            end_time = item[user_spk][n]["end"]

                        user_sents.append(item[user_spk][n])
                    assert len(user_sents) > 0, "user sent is empty"

                    assist_sents = []
                    for n in range(len(item[assist_spk])):
                        if item[assist_spk][n]["start"] > start_time and item[assist_spk][n]["end"] < end_time:
                            assist_sents.append(item[assist_spk][n])
                    assert len(assist_sents) > 0, "assist sent is empty"

                    audio_A, fs = torchaudio.load(item["path_A"])
                    audio_B, fs = torchaudio.load(item["path_B"])
                    # audio_user = ((audio_A + audio_B) / 2)[:, int(start_time * fs): int(end_time * fs)]
                    if assist_spk == "A":
                        audio_user = (audio_A * echo_ratio + audio_B)[:, int(start_time * fs): int(end_time * fs)]
                    else:
                        audio_user = (audio_A + audio_B * echo_ratio)[:, int(start_time * fs): int(end_time * fs)]
                    # audio_assist = audio_A if assist_spk == "A" else audio_B
                    # audio_assist = audio_assist[:, int(start_time * fs): int(end_time * fs)]

                    if assist_sents[0]["start"] - start_time < self.delta:
                        pad_audio = torch.zeros(
                            (1, int((self.delta - assist_sents[0]["start"] + start_time) * fs))
                        )
                        audio_user = torch.cat(
                            (pad_audio, audio_user), dim=1
                        )
                        # audio_assist = torch.cat(
                        #     (pad_audio, audio_assist), dim=1
                        # )

                        start_time -= (self.delta - assist_sents[0]["start"] + start_time)

                    audio_assist = torch.zeros_like(audio_user)

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for n, sent in enumerate(assist_sents):
                                last_input_ids = input_ids.clone()
                                last_input_type_ids = input_type_ids.clone()
                                last_labels = labels.clone()
                                last_loss_weights = loss_weights.clone()

                                sent_size = int((sent["end"] - start_time) * fs) - int((sent["start"] - start_time) * fs)
                                audio_assist[:, int((sent["start"] - start_time) * fs): int((sent["end"] - start_time) * fs)] = audio_A[:, int(sent["start"] * fs): int(sent["start"] * fs) + sent_size] if assist_spk == "A" else audio_B[:, int(sent["start"] * fs): int(sent["start"] * fs) + sent_size]

                                n_time_block = math.ceil((sent["start"] - start_time) / self.delta) - sum(n_time_blocks)
                                n_time_blocks.append(n_time_block)

                                for _ in range(n_time_block - 1):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                    labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                if len(sent["text"]) == 0:
                                    if n == 0:
                                        raise ValueError("the first assist sent text is empty")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        break
                                # assert len(sent["text"]) > 0, "assist sent text is empty"

                                answer_text = sent["text"] + "<|eot_id|>"
                                answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                if self.speech_synthesizer_type == "cosy":
                                    audio_seg_assist = audio_assist[:, int((sent["start"] - start_time) * fs): int((sent["end"] - start_time) * fs)]
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio_seg_assist, cpu=True)
                                    tts_features.append(
                                        (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                    )

                                    sent_lens.append(len(answer_text_input_ids))

                                n_time_block = math.floor((sent["end"] - start_time) / self.delta) - sum(n_time_blocks)
                                n_time_blocks.append(n_time_block)

                                text_idx = 0
                                time_idx = 0
                                while text_idx < len(answer_text_input_ids):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    if text_idx == 0:
                                        cur_text = ""
                                        time_idx -= 1
                                        cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if text_idx == 0:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                    else:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    else:
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    labels = torch.cat((labels, cur_labels))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                    text_idx += self.num_text_tokens
                                    time_idx += 1

                                n_used_time_block = time_idx

                                if n_used_time_block >= n_time_block:
                                    if n == 0:
                                        raise ValueError("the first answer is too long")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        tts_features = tts_features[:-1]
                                        sent_lens = sent_lens[:-1]

                                        break
                                # assert n_used_time_block < n_time_block, "too long answer"

                                if len(input_ids) == len(labels):
                                    input_ids = input_ids[:-1]
                                    input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    if time_idx == n_used_time_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if time_idx == n_time_block - 1:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                            assert not self.turn_wise_encode, "turn_wise_encode should be False for real_conv task"

                            env_stream.append(audio_user)
                            env_stream.append(torch.zeros(1, fs * 1))
                            assist_stream.append(audio_assist)
                            assist_stream.append(torch.zeros(1, fs * 1))
                            env_stream = torch.cat(env_stream, dim=1)
                            assist_stream = torch.cat(assist_stream, dim=1)

                            if self.lhotse_fbank:
                                env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                            else:
                                env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                            env_fbank_feature_len = env_fbank_feature.size(0)
                            assist_fbank_feature_len = assist_fbank_feature.size(0)

                            env_fbank_features.append(env_fbank_feature)
                            assist_fbank_features.append(assist_fbank_feature)
                            env_fbank_feature_lens.append(env_fbank_feature_len)
                            assist_fbank_feature_lens.append(assist_fbank_feature_len)

                            n_speech_tokens.append(
                                (input_ids == self.audio_pad_token_id).sum().item()
                            )

                            env_stream = []
                            assist_stream = []
                            n_time_blocks = []

                            attention_mask = torch.ones_like(input_ids)

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "conv_multi_speaker":
                try:
                    assert not self.turn_wise_encode, "turn_wise_encode must be False for conv_multi_speaker task."

                    conv = item["text"]
                    last_assist_idx = next((i for i, d in reversed(list(enumerate(conv))) if d.get('spk') == 'assist'), -1)
                    assert last_assist_idx > 0, "last assistant turn must be at least the second turn."

                    if self.template == "default":
                        if self.backbone == "llama3":
                            if self.use_multi_speaker_prompt:
                                cur_text = "<|begin_of_text|>You are in a multi-speaker conversation. Please respond appropriately at the right time." + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            else:
                                cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for n in range(0, last_assist_idx + 1):
                                audio, fs = torchaudio.load(conv[n]["path"])
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                    fs = 16000
                                audio = audio[:1].contiguous()

                                if conv[n]["spk"] != "assist":
                                    env_stream.append(audio)
                                    assist_stream.append(torch.zeros_like(audio))

                                else:
                                    n_time_block = math.ceil(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                    n_time_blocks.append(n_time_block)

                                    for _ in range(n_time_block - 1):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                        labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                    assert len(conv[n]["text"]) > 0, "empty text"
                                    answer_text = conv[n]["text"] + "<|eot_id|>"
                                    answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                    if self.speech_synthesizer_type == "cosy":
                                        # [Yu] check before release
                                        codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", conv[n]["path"].replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                        if os.path.exists(codec_name):
                                            cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                        else:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            torch.save(cosy_speech_token, codec_name)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                        if self.num_text_tokens == 2:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                            )
                                        else:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                            )

                                        sent_lens.append(len(answer_text_input_ids))

                                    n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio * echo_ratio)
                                    assist_stream.append(audio)

                                    text_idx = 0
                                    time_idx = 0
                                    while text_idx < len(answer_text_input_ids):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if text_idx == 0:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                        else:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        labels = torch.cat((labels, cur_labels))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    n_used_time_block = time_idx
                                    assert n_used_time_block < n_time_block, "too long answer"

                                    if len(input_ids) == len(labels):
                                        input_ids = input_ids[:-1]
                                        input_type_ids = input_type_ids[:-1]

                                    for time_idx in range(n_used_time_block, n_time_block):
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if time_idx == n_time_block - 1:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.diff_shift:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:self.num_audio_embs] = -100
                                        cur_labels[-3:] = -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                    labels = torch.cat((labels, cur_labels))

                                    if sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 10:
                                        break

                            if not self.turn_wise_encode:
                                env_stream.append(torch.zeros(1, fs * 1))
                                assist_stream.append(torch.zeros(1, fs * 1))
                                env_stream = torch.cat(env_stream, dim=1)
                                assist_stream = torch.cat(assist_stream, dim=1)

                                if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                    env_stream_np = env_stream.squeeze().numpy()
                                    noise_idx = random.randint(0, len(noisefilenames) - 1)
                                    if random.random() < 0.6:
                                        if random.random() < 0.5:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                        else:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                    env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                                if self.lhotse_fbank:
                                    env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                    assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                else:
                                    env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                    assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                env_fbank_feature_len = env_fbank_feature.size(0)
                                assist_fbank_feature_len = assist_fbank_feature.size(0)

                                env_fbank_features.append(env_fbank_feature)
                                assist_fbank_features.append(assist_fbank_feature)
                                env_fbank_feature_lens.append(env_fbank_feature_len)
                                assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                n_speech_tokens.append(
                                    (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                                )

                                env_stream = []
                                assist_stream = []
                                n_time_blocks = []
                            
                            attention_mask = torch.ones_like(input_ids)

                            n_speech_tokens[-1] += self.num_audio_embs

                    assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < self.max_audio_len, "too long audio"
                    assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "qa_reasoning":
                try:
                    if self.speech_synthesizer_type == "cosy":
                        answer_text_input_ids = []
                        for n in range(len(item["sentences"])):
                            sent = item["sentences"][n]
                            if n == len(item["sentences"]) - 1:
                                if self.backbone == "llama3":
                                    sent += "<|eot_id|>"
                            sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            answer_text_input_ids.append(sent_tokens["input_ids"][0])
                            sent_lens.append(len(sent_tokens["input_ids"][0]))
                        answer_text_input_ids = torch.cat(answer_text_input_ids, dim=0)
                    else:
                        answer_text = item["text"]
                        assert len(answer_text) > 0, "answer is empty"
                        if self.backbone == "llama3":
                            answer_text += "<|eot_id|>"
                        answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                        answer_text_input_ids = answer_text_tokens["input_ids"][0]

                    reason_text = item["reason"]
                    assert len(reason_text) > 0, "reason is empty"
                    if self.add_eor_token:
                        reason_text += "<|end_of_reasoning|>"
                    reason_text_tokens = self.tokenizer(reason_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                    reason_text_input_ids = reason_text_tokens["input_ids"][0]

                    if self.use_text_question:
                        question_path = random.sample(self.reason_question_data, 1)[0]["path"]
                        while not os.path.exists(question_path):
                            question_path = random.sample(self.reason_question_data, 1)[0]["path"]
                    else:
                        question_path = item["path"][0]
                    audio, fs = torchaudio.load(question_path)
                    if fs != 16000:
                        audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                        fs = 16000
                    env_stream.append(audio)
                    assist_stream.append(torch.zeros_like(audio))
                    n_time_block = int((audio.shape[1] / fs) // self.delta) # [Yu] check before release

                    if self.template == "default":
                        if self.backbone == "llama3":
                            begin_of_reason_token = self.tokenizer("<|reserved_special_token_0|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                            end_of_reason_token = self.tokenizer("<|reserved_special_token_1|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]

                            if self.use_text_question:
                                cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>".format(item["Q"])
                            else:
                                cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>".format(self.prompts["qa"])
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for _ in range(n_time_block - 1):
                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                            text_idx = 0
                            reason_text_idx = 0
                            time_idx = 0
                            while text_idx < len(answer_text_input_ids):
                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                if text_idx == 0:
                                    cur_text = ""
                                    time_idx -= 1
                                    cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                if reason_text_idx < len(reason_text_input_ids):
                                    cur_reason_tokens = torch.cat((begin_of_reason_token, reason_text_input_ids[reason_text_idx: reason_text_idx+self.num_reason_tokens], end_of_reason_token))
                                else:
                                    cur_reason_tokens = torch.tensor([], dtype=cur_text_input_ids.dtype)
                                cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1], cur_reason_tokens))
                                input_ids = torch.cat((input_ids, cur_input_ids))
                                cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                if text_idx == 0:
                                    if cur_reason_tokens.shape[0] > 0:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1-cur_reason_tokens.shape[0]: -cur_reason_tokens.shape[0]] = 1
                                    else:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                else:
                                    if cur_reason_tokens.shape[0] > 0:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-cur_reason_tokens.shape[0]: -cur_reason_tokens.shape[0]] = 1
                                    else:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                # Reason-token labels and weights.
                                # When reason_loss_weight > 0: begin_of_reason predicts r0,
                                # r0 predicts r1, …, r_{R-2} predicts r_{R-1}; the last
                                # reason token and end_of_reason carry no loss target.
                                r_len = cur_reason_tokens.shape[0] - 2  # actual reason tokens (excl. begin/end)
                                if self.reason_loss_weight > 0 and r_len > 0:
                                    cur_reason_labels = torch.cat((
                                        reason_text_input_ids[reason_text_idx: reason_text_idx + r_len].to(labels.dtype),
                                        torch.full((2,), -100, dtype=labels.dtype),
                                    ))
                                    cur_reason_loss_weights = torch.full((cur_reason_tokens.shape[0],), self.reason_loss_weight)
                                else:
                                    cur_reason_labels = torch.ones_like(cur_reason_tokens) * (-100)
                                    cur_reason_loss_weights = torch.ones(cur_reason_tokens.shape[0]).float()
                                if text_idx == 0:
                                    if self.diff_shift:
                                        cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                    else:
                                        cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                else:
                                    cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                labels = torch.cat((labels, cur_labels))
                                r_tokens_len = cur_reason_tokens.shape[0]
                                if text_idx == 0:
                                    if self.diff_shift:
                                        loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2 - r_tokens_len).float(), cur_reason_loss_weights))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1 - r_tokens_len).float(), cur_reason_loss_weights))
                                else:
                                    loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float(), cur_reason_loss_weights))

                                text_idx += self.num_text_tokens
                                reason_text_idx += self.num_reason_tokens
                                time_idx += 1

                            assert reason_text_idx >= len(reason_text_input_ids) and input_ids[-1] != 128003, "reasoning text too long"

                            if len(input_ids) == len(labels) - 1:
                                cur_text = self.tokenizer.audio_pad_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))
                            else:
                                input_type_ids[-1] = 0
                            attention_mask = torch.ones_like(input_ids)

                    if self.add_assist_stream:
                        if self.speech_synthesizer_type == "cosy":
                            if self.num_text_tokens == 2:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                            else:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.3 + 0.4) * fs)))
                            assist_stream.append(env_stream[-1])

                        for path in item["path_a"]:
                            audio, fs = torchaudio.load(path)
                            if fs != 16000:
                                audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                fs = 16000
                            env_stream.append(audio * echo_ratio)
                            assist_stream.append(audio)

                            if self.speech_synthesizer_type == "cosy":
                                # [Yu] check before release
                                codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", path.replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                if os.path.exists(codec_name):
                                    cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                else:
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                    torch.save(cosy_speech_token, codec_name)
                                tts_features.append(
                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                )

                        assert len(sent_lens) == len(tts_features)

                        if self.template == "default":
                            if self.backbone == "llama3":
                                n_time_block = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - n_time_block

                                n_used_time_block = time_idx
                                assert n_used_time_block < n_time_block, "too long answer"

                                input_ids = input_ids[:-1]
                                input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    if time_idx == n_used_time_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if time_idx == n_time_block - 1:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                    else:
                        env_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in env_stream]))))
                        assist_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in assist_stream]))))
                    env_stream = torch.cat(env_stream, dim=1)
                    assist_stream = torch.cat(assist_stream, dim=1)
                    assert env_stream.shape[1] / fs < self.max_audio_len, "too long audio"
                    assert math.ceil((input_ids == self.audio_pad_token_id).sum() / self.num_audio_embs) < env_stream.shape[1] / fs / self.delta - 10, "too long answer"
                    assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                        env_stream_np = env_stream.squeeze().numpy()
                        noise_idx = random.randint(0, len(noisefilenames) - 1)
                        if random.random() < 0.6:
                            if random.random() < 0.5:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                            else:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                        else:
                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                        env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                    if self.lhotse_fbank:
                        env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                        assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                    else:
                        env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                        assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                    env_fbank_feature_len = env_fbank_feature.size(0)
                    assist_fbank_feature_len = assist_fbank_feature.size(0)

                    env_fbank_features.append(env_fbank_feature)
                    assist_fbank_features.append(assist_fbank_feature)
                    env_fbank_feature_lens.append(env_fbank_feature_len)
                    assist_fbank_feature_lens.append(assist_fbank_feature_len)

                    n_speech_tokens.append(
                        (input_ids == self.audio_pad_token_id).sum().item()
                    )

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "qa_latent_reasoning":
                try:
                    # --- tokenize answer text ---
                    if self.speech_synthesizer_type == "cosy":
                        answer_text_input_ids = []
                        for n in range(len(item["sentences"])):
                            sent = item["sentences"][n]
                            if n == len(item["sentences"]) - 1:
                                if self.backbone == "llama3":
                                    sent += "<|eot_id|>"
                            sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            answer_text_input_ids.append(sent_tokens["input_ids"][0])
                            sent_lens.append(len(sent_tokens["input_ids"][0]))
                        answer_text_input_ids = torch.cat(answer_text_input_ids, dim=0)
                    else:
                        answer_text = item["text"]
                        assert len(answer_text) > 0, "answer is empty"
                        if self.backbone == "llama3":
                            answer_text += "<|eot_id|>"
                        answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                        answer_text_input_ids = answer_text_tokens["input_ids"][0]

                    # --- tokenize latent target source text ---
                    latent_reason_text = self._get_latent_source_text(item)
                    reason_text_tokens = self.tokenizer(latent_reason_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                    reason_text_input_ids = reason_text_tokens["input_ids"][0]

                    # --- load audio ---
                    audio, fs = torchaudio.load(item["path"][0])
                    if fs != 16000:
                        audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                        fs = 16000
                    env_stream.append(audio)
                    assist_stream.append(torch.zeros_like(audio))
                    n_time_block = int((audio.shape[1] / fs) // self.delta)
                    assert n_time_block > 1, "n_time_block is too small"

                    if self.template == "default":
                        if self.backbone == "llama3":
                            latent_accumulate_interleave = (
                                self.enable_latent_reasoning
                                and self.latent_accumulate_interleave
                            )
                            use_init_latent_embed = (
                                latent_accumulate_interleave
                                and self.use_init_latent_embed
                            )
                            legacy_latent_accumulate = (
                                self.enable_latent_reasoning
                                and self.latent_accumulate
                                and not self.latent_accumulate_interleave
                            )
                            think_token_id = self.tokenizer.convert_tokens_to_ids(
                                self.tokenizer.think_token
                            )
                            latent_embed_token_id = None
                            if latent_accumulate_interleave:
                                latent_embed_token_id = self.tokenizer.convert_tokens_to_ids(
                                    self.tokenizer.latent_embed_token
                                )

                            # --- first time block (prompt) ---
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs
                            if use_init_latent_embed and self.latent_freq == 1:
                                cur_text += self.tokenizer.latent_embed_token
                            cur_text += "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            # track latent positions:
                            # Standard mode:
                            #   positions[0] = initial latent predictor position
                            #                  (prompt_end by default, or the
                            #                  initial <|latent_embed|> anchor
                            #                  when use_init_latent_embed=True)
                            #   positions[1:] = think tokens to replace with latent embeddings
                            # Accumulate mode:
                            #   latent_mask uses:
                            #     1.0 for active think positions,
                            #     2.0 for latent target positions,
                            #     3.0 when a position is both active and a latent target.
                            latent_positions = []
                            latent_accum_active_positions = []   # active think positions (accumulate mode)
                            latent_accum_embed_positions = []    # latent target positions (accumulate mode)
                            accum_part_count = 0  # counter for accumulate mode
                            insert_latent_embed = False
                            first_latent = True
                            init_prompt_latent_pos = None
                            interleave_ce_idx = 0
                            if self.enable_latent_reasoning:
                                if latent_accumulate_interleave:
                                    assert not self.add_duplex_head, "latent_accumulate_interleave is not supported with duplex_head"
                                    if use_init_latent_embed and self.latent_freq == 1:
                                        latent_pos = (input_ids == latent_embed_token_id).nonzero(as_tuple=True)[0]
                                        if latent_pos.numel() == 0:
                                            raise ValueError("Expected initial <|latent_embed|> in prompt when use_init_latent_embed=True and latent_freq=1")
                                        init_prompt_latent_pos = int(latent_pos[-1].item())
                                        latent_positions.append(init_prompt_latent_pos)
                                        first_latent = False
                                    elif self.latent_freq == 1:
                                        latent_positions.append(len(input_ids) - 1)  # prompt_end predicts first latent
                                        first_latent = False
                                elif legacy_latent_accumulate:
                                    assert not self.add_duplex_head, "latent_accumulate is not supported with duplex_head"
                                    if self.latent_freq == 1:
                                        latent_accum_active_positions.append(len(input_ids) - 1)
                                        accum_part_count += 1

                                        if accum_part_count % self.latent_split_n == 0:
                                            insert_latent_embed = True
                                else:
                                    latent_positions.append(len(input_ids) - 1)  # prompt_end

                            # track duplex positions (last audio_pad per time block) and targets
                            duplex_positions = []
                            duplex_targets = []
                            if self.add_duplex_head:
                                # first time block (prompt): last audio_pad at index num_audio_embs (0-indexed)
                                duplex_positions.append(self.num_audio_embs)
                                duplex_targets.append(1 if n_time_block <= 1 else 0)

                            # --- compressed reason labels for think positions ---
                            # Mirrors latent target construction, including the
                            # interpolation path when enabled.
                            if latent_accumulate_interleave:
                                n_think = n_time_block // self.latent_freq
                                if not use_init_latent_embed:
                                    n_think -= 1
                            else:
                                n_think = n_time_block - 1
                            compressed_reason_labels = None
                            if ((self.add_duplex_head and self.enable_latent_reasoning) or latent_accumulate_interleave) and n_think > 0:
                                pad_token_id = think_token_id
                                if self.latent_pad_with_ellipsis:
                                    ellipsis_ids = self.tokenizer(
                                        "...",
                                        padding=False,
                                        return_token_type_ids=False,
                                        add_special_tokens=False,
                                        return_tensors="pt",
                                    )["input_ids"][0]
                                    assert ellipsis_ids.numel() == 1, f"'...' should map to one token, got {ellipsis_ids.tolist()}"
                                    pad_token_id = ellipsis_ids[0].item()
                                compressed_reason_labels = self._sample_latent_target_token_ids(
                                    reason_text_input_ids,
                                    n_think,
                                    pad_token_id,
                                ).tolist()

                            if (
                                use_init_latent_embed
                                and self.latent_freq == 1
                                and init_prompt_latent_pos is not None
                                and compressed_reason_labels is not None
                                and self.latent_accumulate_interleave_ce_loss_weight > 0.0
                            ):
                                ce_pos = init_prompt_latent_pos + 1
                                if ce_pos < labels.shape[0]:
                                    labels[ce_pos] = compressed_reason_labels[interleave_ce_idx]
                                    loss_weights[ce_pos] = self.latent_accumulate_interleave_ce_loss_weight
                                    interleave_ce_idx += 1

                            # --- listening stage: audio_pad + think per time block ---
                            for tb_i in range(n_time_block - 1):
                                if latent_accumulate_interleave:
                                    has_latent_token = False
                                    if (tb_i + 2) % self.latent_freq == 0 and (
                                        use_init_latent_embed or not first_latent
                                    ):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.latent_embed_token + self.tokenizer.think_token
                                        has_latent_token = True
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")

                                    input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))

                                    if (tb_i + 2) % self.latent_freq == 0:
                                        if has_latent_token:
                                            latent_positions.append(len(input_ids) - 2)
                                            first_latent = False

                                            latent_ce_label = torch.tensor([-100], dtype=torch.long)
                                            if (
                                                compressed_reason_labels is not None
                                                and interleave_ce_idx < len(compressed_reason_labels)
                                            ):
                                                latent_ce_label = torch.tensor(
                                                    [compressed_reason_labels[interleave_ce_idx]],
                                                    dtype=torch.long,
                                                )
                                                interleave_ce_idx += 1

                                            if self.latent_accumulate_interleave_ce_loss_weight > 0.:
                                                cur_labels = torch.cat((cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100), latent_ce_label))
                                            else:
                                                cur_labels = torch.cat((cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs + 1,), -100)))
                                            cur_loss_weights = torch.cat((torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float(), torch.ones(1).float() * self.latent_accumulate_interleave_ce_loss_weight))
                                        elif first_latent:
                                            latent_positions.append(len(input_ids) - 1)
                                            first_latent = False

                                            cur_labels = torch.cat((cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                            cur_loss_weights = torch.cat((torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))
                                    else:
                                        cur_labels = torch.cat((cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        cur_loss_weights = torch.cat((torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))
                                    labels = torch.cat((labels, cur_labels))
                                    loss_weights = torch.cat((loss_weights, cur_loss_weights))
                                else:
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    add_to_last_input = insert_latent_embed and self.latent_accumulate_add_to_last_input
                                    add_to_next_input = insert_latent_embed and self.latent_accumulate_add_to_next_input
                                    prepend_latent_embed = insert_latent_embed and not (add_to_last_input or add_to_next_input)
                                    if insert_latent_embed:
                                        if add_to_last_input:
                                            latent_accum_embed_positions.append(len(input_ids) - 1)
                                        elif prepend_latent_embed:
                                            cur_text = self.tokenizer.latent_embed_token + cur_text
                                            latent_accum_embed_positions.append(len(input_ids))
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")

                                    if self.add_duplex_head:
                                        # last audio_pad of this block = position before think
                                        duplex_positions.append(len(input_ids) + self.num_audio_embs - 1)
                                        duplex_targets.append(1 if tb_i == n_time_block - 2 else 0)

                                    input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))

                                    # label for think position: compressed reason token or think token
                                    if compressed_reason_labels is not None:
                                        think_label = torch.tensor([compressed_reason_labels[tb_i]], dtype=torch.long)
                                    else:
                                        think_label = cur_text_tokens["input_ids"][0][-1:]
                                    n_audio_prefix = self.num_audio_embs + (1 if prepend_latent_embed else 0)
                                    labels = torch.cat((labels, think_label, torch.full((n_audio_prefix,), -100)))
                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(n_audio_prefix).float()))
                                    if add_to_next_input:
                                        latent_accum_embed_positions.append(len(input_ids) - 1)

                                    insert_latent_embed = False

                                    if self.enable_latent_reasoning and not legacy_latent_accumulate:
                                        latent_positions.append(len(input_ids) - 1)  # think token position

                                    # Accumulate mode: mark active think positions and,
                                    # after every full group, either insert
                                    # <|latent_embed|>, target the previous input, or
                                    # defer the target to the next block input.
                                    if legacy_latent_accumulate:
                                        # Active think block: every f-th block (0-indexed: f-1, 2f-1, 3f-1, ...)
                                        if (tb_i + 2) % self.latent_freq == 0:
                                            latent_accum_active_positions.append(len(input_ids) - 1)
                                            accum_part_count += 1

                                            # After n parts accumulated, emit one full latent target.
                                            if accum_part_count % self.latent_split_n == 0:
                                                insert_latent_embed = True

                            # --- speaking stage: assistant header + answer tokens ---
                            reason_speak_input_ids = None
                            begin_of_reason_token = None
                            end_of_reason_token = None
                            if self.latent_explicit_reason:
                                reason_speak_text = item.get("reason2", None)
                                if not reason_speak_text:
                                    reason_speak_text = item["reason"]
                                assert len(reason_speak_text) > 0, "reason2/reason is empty"
                                if self.add_eor_token:
                                    reason_speak_text += "<|end_of_reasoning|>"
                                reason_speak_tokens = self.tokenizer(
                                    reason_speak_text,
                                    padding=False,
                                    return_token_type_ids=False,
                                    add_special_tokens=False,
                                    return_tensors="pt",
                                )
                                reason_speak_input_ids = reason_speak_tokens["input_ids"][0]
                                begin_of_reason_token = self.tokenizer(
                                    "<|reserved_special_token_0|>",
                                    padding=False,
                                    return_token_type_ids=False,
                                    add_special_tokens=False,
                                    return_tensors="pt",
                                )["input_ids"][0]
                                end_of_reason_token = self.tokenizer(
                                    "<|reserved_special_token_1|>",
                                    padding=False,
                                    return_token_type_ids=False,
                                    add_special_tokens=False,
                                    return_tensors="pt",
                                )["input_ids"][0]

                            text_idx = 0
                            reason_speak_idx = 0
                            time_idx = 0
                            while text_idx < len(answer_text_input_ids):
                                prepend_latent_embed = False
                                add_to_next_input = False
                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                if text_idx == 0:
                                    cur_text = ""
                                    time_idx -= 1
                                    cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    add_to_last_input = insert_latent_embed and self.latent_accumulate_add_to_last_input
                                    add_to_next_input = insert_latent_embed and self.latent_accumulate_add_to_next_input
                                    prepend_latent_embed = insert_latent_embed and not (add_to_last_input or add_to_next_input)
                                    if insert_latent_embed:
                                        if add_to_last_input:
                                            latent_accum_embed_positions.append(len(input_ids) - 1)
                                        elif prepend_latent_embed:
                                            cur_text = self.tokenizer.latent_embed_token + cur_text
                                            latent_accum_embed_positions.append(len(input_ids))
                                    elif latent_accumulate_interleave and len(latent_positions) > 0:
                                        cur_text = self.tokenizer.latent_embed_token + cur_text
                                        latent_positions.append(len(input_ids))
                                elif self.add_duplex_head:
                                    # speaking blocks with audio: last audio_pad position
                                    duplex_positions.append(len(input_ids) + self.num_audio_embs - 1)
                                    duplex_targets.append(1)  # speaking
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                answer_input_slice = answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]
                                if self.latent_explicit_reason and reason_speak_idx < len(reason_speak_input_ids):
                                    cur_reason_tokens = torch.cat((
                                        begin_of_reason_token,
                                        reason_speak_input_ids[reason_speak_idx: reason_speak_idx + self.num_reason_tokens],
                                        end_of_reason_token,
                                    ))
                                else:
                                    cur_reason_tokens = torch.tensor([], dtype=cur_text_input_ids.dtype)
                                cur_input_ids = torch.cat((cur_text_input_ids, answer_input_slice, cur_reason_tokens))
                                next_input_target_pos = len(input_ids) if add_to_next_input else None
                                input_ids = torch.cat((input_ids, cur_input_ids))
                                cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                if text_idx == 0:
                                    if cur_reason_tokens.shape[0] > 0:
                                        cur_input_type_ids[-answer_input_slice.shape[0]-1-cur_reason_tokens.shape[0]: -cur_reason_tokens.shape[0]] = 1
                                    else:
                                        cur_input_type_ids[-answer_input_slice.shape[0]-1:] = 1
                                else:
                                    if cur_reason_tokens.shape[0] > 0:
                                        cur_input_type_ids[-answer_input_slice.shape[0]-cur_reason_tokens.shape[0]: -cur_reason_tokens.shape[0]] = 1
                                    else:
                                        cur_input_type_ids[-answer_input_slice.shape[0]:] = 1
                                input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                r_len = cur_reason_tokens.shape[0] - 2  # actual reason tokens (excl. begin/end)
                                if self.reason_loss_weight > 0 and r_len > 0:
                                    cur_reason_labels = torch.cat((
                                        reason_speak_input_ids[reason_speak_idx: reason_speak_idx + r_len].to(labels.dtype),
                                        torch.full((2,), -100, dtype=labels.dtype),
                                    ))
                                    cur_reason_loss_weights = torch.full((cur_reason_tokens.shape[0],), self.reason_loss_weight)
                                else:
                                    cur_reason_labels = torch.ones_like(cur_reason_tokens) * (-100)
                                    cur_reason_loss_weights = torch.ones(cur_reason_tokens.shape[0]).float()
                                if text_idx == 0:
                                    if self.diff_shift:
                                        if prepend_latent_embed or (latent_accumulate_interleave and len(latent_positions) > 0):
                                            cur_labels = torch.cat((cur_text_input_ids[1:2], torch.full((1,), -100, dtype=labels.dtype), cur_text_input_ids[2:3], torch.full_like(cur_text_input_ids[3:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                    else:
                                        if prepend_latent_embed or (latent_accumulate_interleave and len(latent_positions) > 0):
                                            cur_labels = torch.cat((cur_text_input_ids[1:2], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                else:
                                    cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens], cur_reason_labels))
                                labels = torch.cat((labels, cur_labels))
                                r_tokens_len = cur_reason_tokens.shape[0]
                                if text_idx == 0:
                                    if self.diff_shift:
                                        if prepend_latent_embed or (latent_accumulate_interleave and len(latent_positions) > 0):
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(1).float(), torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 3 - r_tokens_len).float(), cur_reason_loss_weights))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2 - r_tokens_len).float(), cur_reason_loss_weights))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1 - r_tokens_len).float(), cur_reason_loss_weights))
                                else:
                                    loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0] - r_tokens_len).float(), cur_reason_loss_weights))
                                if next_input_target_pos is not None:
                                    latent_accum_embed_positions.append(next_input_target_pos)

                                insert_latent_embed = False

                                text_idx += self.num_text_tokens
                                if self.latent_explicit_reason:
                                    reason_speak_idx += self.num_reason_tokens
                                time_idx += 1

                            if self.latent_explicit_reason:
                                assert reason_speak_idx >= len(reason_speak_input_ids) and input_ids[-1] != 128003, "reasoning text too long"

                            if len(input_ids) == len(labels) - 1:
                                cur_text = self.tokenizer.audio_pad_token
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))
                            else:
                                input_type_ids[-1] = 0
                            attention_mask = torch.ones_like(input_ids)

                    if self.add_assist_stream:
                        if self.speech_synthesizer_type == "cosy":
                            if self.num_text_tokens == 2:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)))
                            else:
                                env_stream.append(torch.zeros(1, int((random.random() * 0.3 + 0.4) * fs)))
                            assist_stream.append(env_stream[-1])

                        for path in item["path_a"]:
                            audio, fs = torchaudio.load(path)
                            if fs != 16000:
                                audio = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(audio)
                                fs = 16000
                            env_stream.append(audio * echo_ratio)
                            assist_stream.append(audio)

                            if self.speech_synthesizer_type == "cosy":
                                codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", path.replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                if os.path.exists(codec_name):
                                    cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                else:
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                    torch.save(cosy_speech_token, codec_name)
                                tts_features.append(
                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                )

                        assert len(sent_lens) == len(tts_features)

                        if self.template == "default":
                            if self.backbone == "llama3":
                                n_time_block = math.floor(sum([a.shape[1] for a in env_stream]) / fs / self.delta) - n_time_block

                                n_used_time_block = time_idx
                                assert n_used_time_block < n_time_block, "too long answer"

                                input_ids = input_ids[:-1]
                                input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    if time_idx == n_used_time_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    if self.add_duplex_head:
                                        duplex_positions.append(len(input_ids) + self.num_audio_embs - 1)
                                        duplex_targets.append(0 if time_idx == n_time_block - 1 else 1)

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if time_idx == n_time_block - 1:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                    else:
                        env_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in env_stream]))))
                        assist_stream.append(torch.zeros(1, fs * 120 - int(sum([w.shape[1] for w in assist_stream]))))
                    env_stream = torch.cat(env_stream, dim=1)
                    assist_stream = torch.cat(assist_stream, dim=1)
                    assert env_stream.shape[1] / fs < self.max_audio_len, "too long audio"
                    assert math.ceil((input_ids == self.audio_pad_token_id).sum() / self.num_audio_embs) < env_stream.shape[1] / fs / self.delta - 10, "too long answer"
                    assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                        env_stream_np = env_stream.squeeze().numpy()
                        noise_idx = random.randint(0, len(noisefilenames) - 1)
                        if random.random() < 0.6:
                            if random.random() < 0.5:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                            else:
                                env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                        else:
                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                        env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                    if self.lhotse_fbank:
                        env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                        assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                    else:
                        env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                        assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                    env_fbank_feature_len = env_fbank_feature.size(0)
                    assist_fbank_feature_len = assist_fbank_feature.size(0)

                    env_fbank_features.append(env_fbank_feature)
                    assist_fbank_features.append(assist_fbank_feature)
                    env_fbank_feature_lens.append(env_fbank_feature_len)
                    assist_fbank_feature_lens.append(assist_fbank_feature_len)

                    n_speech_tokens.append(
                        (input_ids == self.audio_pad_token_id).sum().item()
                    )

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    # --- latent reasoning fields ---
                    if self.enable_latent_reasoning:
                        latent_reason_ids = torch.zeros(self.max_seq_len, dtype=torch.long)
                        rlen = min(reason_text_input_ids.shape[0], self.max_seq_len)
                        latent_reason_ids[:rlen] = reason_text_input_ids[:rlen]
                        sample["latent_reason_ids"] = latent_reason_ids
                        sample["latent_reason_len"] = rlen

                        latent_mask = torch.zeros(self.max_seq_len, dtype=torch.float32)
                        if self.latent_accumulate and not self.latent_accumulate_interleave:
                            # Accumulate mode:
                            #   1.0 = active think
                            #   2.0 = latent target position
                            #   3.0 = position is both active and latent target
                            for pos in latent_accum_active_positions:
                                if pos < self.max_seq_len:
                                    latent_mask[pos] = 1.0
                            for pos in latent_accum_embed_positions:
                                if pos < self.max_seq_len:
                                    latent_mask[pos] = 3.0 if latent_mask[pos] == 1.0 else 2.0
                        else:
                            for pos in latent_positions:
                                if pos < self.max_seq_len:
                                    latent_mask[pos] = 1.0
                        sample["latent_mask"] = latent_mask

                    # --- duplex labels ---
                    if self.add_duplex_head:
                        duplex_labels = torch.full((self.max_seq_len,), -100, dtype=torch.long)
                        for pos, tgt in zip(duplex_positions, duplex_targets):
                            if pos < self.max_seq_len:
                                duplex_labels[pos] = tgt
                        sample["duplex_labels"] = duplex_labels

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "ctc_conv":
                try:
                    assert not self.turn_wise_encode, "ctc_conv task not support turn_wise_encode"

                    total_speech_tokens = 0

                    conv = item["dialog_data"]["Dialogue"]

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for n in range(len(conv)):
                                if n % 2 == 0:
                                    assert conv[n]["speaker"] == "UserA", f"UserA should be at index {n}"

                                    if n == len(conv) - 1:
                                        break

                                    audio, fs = torchaudio.load(conv[n]["path_p"][0])
                                    if fs != 16000:
                                        audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                        fs = 16000
                                    audio = audio[:1].contiguous()

                                    n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio)
                                    assist_stream.append(torch.zeros_like(audio))

                                    for _ in range(n_time_block - 1):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                        labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                else:
                                    assert conv[n]["speaker"] == "Assistant", f"Assistant should be at index {n}"

                                    assert len(conv[n]["text"]) > 0, f"Assistant text should be non-empty at index {n}"
                                    answer_text = conv[n]["text"] + "<|eot_id|>"
                                    answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                    audio, fs = torchaudio.load(conv[n]["path"][0])
                                    if fs != 16000:
                                        audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                        fs = 16000
                                    audio = audio[:1].contiguous()

                                    if self.speech_synthesizer_type == "cosy":
                                        codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", conv[n]["path"][0].replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                        if os.path.exists(codec_name):
                                            cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                        else:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            torch.save(cosy_speech_token, codec_name)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                        audio = torch.cat(
                                            (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                        )

                                        sent_lens.append(len(answer_text_input_ids))

                                    n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                    if math.ceil(len(answer_text_input_ids) / self.num_text_tokens) > n_time_block:
                                        new_n_time_block = math.ceil(len(answer_text_input_ids) / self.num_text_tokens) + 1
                                        audio = torch.cat((audio, torch.zeros(1, int((new_n_time_block - n_time_block) * fs))), dim=1)
                                        n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                    n_time_blocks.append(n_time_block)

                                    if "path_s" in conv[n - 1]:
                                        audio_s, fs = torchaudio.load(conv[n - 1]["path_s"][0])
                                        if fs != 16000:
                                            audio_s = torchaudio.transforms.Resample(fs, 16000)(audio_s)
                                            fs = 16000
                                        audio_s = audio_s[:1].contiguous()

                                        if audio_s.shape[1] > audio.shape[1]:
                                            audio = torch.cat((audio, torch.zeros(1, audio_s.shape[1] - audio.shape[1])), dim=1)
                                        else:
                                            audio_s = torch.cat((audio_s, torch.zeros(1, audio.shape[1] - audio_s.shape[1])), dim=1)

                                        env_stream.append(audio_s + audio * echo_ratio)
                                        assist_stream.append(audio)
                                    else:
                                        env_stream.append(audio * echo_ratio)
                                        assist_stream.append(audio)

                                    text_idx = 0
                                    time_idx = 0
                                    while text_idx < len(answer_text_input_ids):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if text_idx == 0:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                        else:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), cur_text_input_ids[self.num_audio_embs+1: self.num_audio_embs+2], torch.full_like(cur_text_input_ids[self.num_audio_embs+2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), torch.full_like(cur_text_input_ids[self.num_audio_embs+1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        labels = torch.cat((labels, cur_labels))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    n_used_time_block = time_idx
                                    assert n_used_time_block < n_time_block, "too long answer"

                                    if len(input_ids) == len(labels):
                                        input_ids = input_ids[:-1]
                                        input_type_ids = input_type_ids[:-1]

                                    for time_idx in range(n_used_time_block, n_time_block):
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if time_idx == n_time_block - 1:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.diff_shift:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:self.num_audio_embs] = -100
                                        cur_labels[-3:] = -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                    labels = torch.cat((labels, cur_labels))

                            if not self.turn_wise_encode:
                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                                env_stream = torch.cat(env_stream, dim=1)
                                assist_stream = torch.cat(assist_stream, dim=1)

                                if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                    env_stream_np = env_stream.squeeze().numpy()
                                    noise_idx = random.randint(0, len(noisefilenames) - 1)
                                    if random.random() < 0.6:
                                        if random.random() < 0.5:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                        else:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                    env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                                if self.lhotse_fbank:
                                    env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                    assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                else:
                                    env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                    assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                env_fbank_feature_len = env_fbank_feature.size(0)
                                assist_fbank_feature_len = assist_fbank_feature.size(0)

                                env_fbank_features.append(env_fbank_feature)
                                assist_fbank_features.append(assist_fbank_feature)
                                env_fbank_feature_lens.append(env_fbank_feature_len)
                                assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                n_speech_tokens.append(
                                    (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                                )

                                env_stream = []
                                assist_stream = []
                                n_time_blocks = []
                            
                            attention_mask = torch.ones_like(input_ids)

                            n_speech_tokens[-1] += self.num_audio_embs

                            assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < 150, "too long audio"
                            assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "clarification":
                try:
                    assert not self.turn_wise_encode, "clarification task not support turn_wise_encode"

                    total_speech_tokens = 0

                    conv = item["text"]

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for n in range(len(conv)):
                                audio, fs = torchaudio.load(conv[n]["path"])
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                    fs = 16000
                                audio = audio[:1].contiguous()

                                if n % 2 == 0:
                                    assert conv[n]["spk"] == "user", "user should be at turn even"
                                else:
                                    assert conv[n]["spk"] == "assistant", "assistant should be at turn odd"

                                if n % 2 == 0:
                                    if n == len(conv) - 1:
                                        break

                                    n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio)
                                    assist_stream.append(torch.zeros_like(audio))

                                    for _ in range(n_time_block - 1):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                        labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                else:
                                    assert len(conv[n]["text"]) > 0, "empty text"
                                    answer_text = conv[n]["text"] + "<|eot_id|>"
                                    answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                    if self.speech_synthesizer_type == "cosy":
                                        codec_name = os.path.join("/mnt/bn/audio-visual-llm-data6/datasets/cosy_codecs", conv[n]["path"].replace(".flac", "").replace(".wav", "").replace("/", "--") + ".pt")
                                        if os.path.exists(codec_name):
                                            cosy_speech_token = torch.load(codec_name, map_location="cpu")
                                        else:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            torch.save(cosy_speech_token, codec_name)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                        audio = torch.cat(
                                            (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                        )

                                        sent_lens.append(len(answer_text_input_ids))

                                    n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                    if math.ceil(len(answer_text_input_ids) / self.num_text_tokens) > n_time_block:
                                        new_n_time_block = math.ceil(len(answer_text_input_ids) / self.num_text_tokens) + 1
                                        audio = torch.cat((audio, torch.zeros(1, int((new_n_time_block - n_time_block) * fs))), dim=1)
                                        n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)

                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio * echo_ratio)
                                    assist_stream.append(audio)

                                    text_idx = 0
                                    time_idx = 0
                                    while text_idx < len(answer_text_input_ids):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if text_idx == 0:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                        else:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), cur_text_input_ids[self.num_audio_embs+1: self.num_audio_embs+2], torch.full_like(cur_text_input_ids[self.num_audio_embs+2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), torch.full_like(cur_text_input_ids[self.num_audio_embs+1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        labels = torch.cat((labels, cur_labels))
                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    n_used_time_block = time_idx
                                    assert n_used_time_block < n_time_block, "too long answer"

                                    if len(input_ids) == len(labels):
                                        input_ids = input_ids[:-1]
                                        input_type_ids = input_type_ids[:-1]

                                    for time_idx in range(n_used_time_block, n_time_block):
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if time_idx == n_time_block - 1:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.diff_shift:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:self.num_audio_embs] = -100
                                        cur_labels[-3:] = -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                        loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                    labels = torch.cat((labels, cur_labels))

                            if not self.turn_wise_encode:
                                env_stream.append(torch.zeros(1, fs * 5))
                                assist_stream.append(torch.zeros(1, fs * 5))
                                env_stream = torch.cat(env_stream, dim=1)
                                assist_stream = torch.cat(assist_stream, dim=1)

                                if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                    env_stream_np = env_stream.squeeze().numpy()
                                    noise_idx = random.randint(0, len(noisefilenames) - 1)
                                    if random.random() < 0.6:
                                        if random.random() < 0.5:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                        else:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                    env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                                if self.lhotse_fbank:
                                    env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                    assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                else:
                                    env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                    assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                env_fbank_feature_len = env_fbank_feature.size(0)
                                assist_fbank_feature_len = assist_fbank_feature.size(0)

                                env_fbank_features.append(env_fbank_feature)
                                assist_fbank_features.append(assist_fbank_feature)
                                env_fbank_feature_lens.append(env_fbank_feature_len)
                                assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                n_speech_tokens.append(
                                    (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                                )

                                env_stream = []
                                assist_stream = []
                                n_time_blocks = []

                            attention_mask = torch.ones_like(input_ids)

                            n_speech_tokens[-1] += self.num_audio_embs

                            assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < 150, "too long audio"
                            assert input_ids.shape[0] <= self.max_seq_len, "too long sequence"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "backchanneling":
                try:
                    total_speech_tokens = 0

                    audio_A, fs = torchaudio.load(item["path_user"])
                    audio_B, fs = torchaudio.load(item["path_assistant"])
                    audio_user = (audio_A + audio_B * echo_ratio)[:, int(item["t0"] * fs): int(item["t1"] * fs)]

                    start_time = item["t0"]
                    assist_sents = item["assistant"]

                    if assist_sents[0]["start"] - start_time < self.delta:
                        pad_audio = torch.zeros(
                            (1, int((self.delta - assist_sents[0]["start"] + start_time) * fs))
                        )
                        audio_user = torch.cat(
                            (pad_audio, audio_user), dim=1
                        )

                        start_time -= (self.delta - assist_sents[0]["start"] + start_time)

                    audio_assist = torch.zeros_like(audio_user)

                    if self.template == "default":
                        if self.backbone == "llama3":
                            if self.use_bc_prompt:
                                cur_text = "<|begin_of_text|>Listen to this speech and use backchanneling at appropriate moments." + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            else:
                                cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()

                            for n, sent in enumerate(assist_sents):
                                last_input_ids = input_ids.clone()
                                last_input_type_ids = input_type_ids.clone()
                                last_labels = labels.clone()
                                last_loss_weights = loss_weights.clone()

                                sent_size = int((sent["end"] - start_time) * fs) - int((sent["start"] - start_time) * fs)
                                audio_assist[:, int((sent["start"] - start_time) * fs): int((sent["end"] - start_time) * fs)] = audio_B[:, int(sent["start"] * fs): int(sent["start"] * fs) + sent_size]

                                n_time_block = math.ceil((sent["start"] - start_time) / self.delta) - sum(n_time_blocks)
                                if n_time_block <= 0:
                                    if n == 0:
                                        raise ValueError(f"n_time_block is {n_time_block}")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        break
                                n_time_blocks.append(n_time_block)

                                for _ in range(n_time_block - 1):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                    labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                if len(sent["text"]) == 0:
                                    if n == 0:
                                        raise ValueError("the first assist sent text is empty")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        break

                                answer_text = sent["text"] + "<|eot_id|>"
                                answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                n_time_block = math.ceil((sent["end"] - start_time) / self.delta) - sum(n_time_blocks)
                                if n_time_block <= 0:
                                    if n == 0:
                                        raise ValueError(f"n_time_block is {n_time_block}")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        break

                                if math.ceil(len(answer_text_input_ids) / self.num_text_tokens) > n_time_block:
                                    n_time_block = math.ceil(len(answer_text_input_ids) / self.num_text_tokens) + 1
                                n_time_blocks.append(n_time_block)

                                if self.speech_synthesizer_type == "cosy":
                                    audio_seg_assist = audio_assist[:, int((sent["start"] - start_time) * fs): int((sent["end"] - start_time) * fs)]
                                    cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio_seg_assist, cpu=True)
                                    tts_features.append(
                                        (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                    )

                                    sent_lens.append(len(answer_text_input_ids))
                                
                                text_idx = 0
                                time_idx = 0
                                while text_idx < len(answer_text_input_ids):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    if text_idx == 0:
                                        cur_text = ""
                                        time_idx -= 1
                                        cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if text_idx == 0:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                    else:
                                        cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    else:
                                        if self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), cur_text_input_ids[self.num_audio_embs+1: self.num_audio_embs+2], torch.full_like(cur_text_input_ids[self.num_audio_embs+2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[self.num_audio_embs: self.num_audio_embs+1], torch.full((self.num_audio_embs,), -100).to(labels.dtype), torch.full_like(cur_text_input_ids[self.num_audio_embs+1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    labels = torch.cat((labels, cur_labels))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                    text_idx += self.num_text_tokens
                                    time_idx += 1

                                n_used_time_block = time_idx

                                if n_used_time_block >= n_time_block:
                                    print("backchanneling text too long")
                                    if n == 0:
                                        raise ValueError("the first answer is too long")
                                    else:
                                        input_ids = last_input_ids
                                        input_type_ids = last_input_type_ids
                                        labels = last_labels
                                        loss_weights = last_loss_weights

                                        tts_features = tts_features[:-1]
                                        sent_lens = sent_lens[:-1]

                                        break

                                if len(input_ids) == len(labels):
                                    input_ids = input_ids[:-1]
                                    input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    if time_idx == n_used_time_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                    else:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if time_idx == n_time_block - 1:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                            assert not self.turn_wise_encode, "turn_wise_encode should be False for backchanneling task"

                            env_stream.append(audio_user)
                            env_stream.append(torch.zeros(1, fs * 3))
                            assist_stream.append(audio_assist)
                            assist_stream.append(torch.zeros(1, fs * 3))
                            env_stream = torch.cat(env_stream, dim=1)
                            assist_stream = torch.cat(assist_stream, dim=1)

                            if self.lhotse_fbank:
                                env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                            else:
                                env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                            env_fbank_feature_len = env_fbank_feature.size(0)
                            assist_fbank_feature_len = assist_fbank_feature.size(0)

                            env_fbank_features.append(env_fbank_feature)
                            assist_fbank_features.append(assist_fbank_feature)
                            env_fbank_feature_lens.append(env_fbank_feature_len)
                            assist_fbank_feature_lens.append(assist_fbank_feature_len)

                            n_speech_tokens.append(
                                (input_ids == self.audio_pad_token_id).sum().item()
                            )

                            env_stream = []
                            assist_stream = []
                            n_time_blocks = []

                            attention_mask = torch.ones_like(input_ids)

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task == "clause_conv_v2":
                try:
                    assert not self.turn_wise_encode, "turn_wise_encode is not supported for clause_conv_v2"

                    add_last = True
                    conv = item["text"]

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()
                            last_assistant_state = None

                            def snapshot_assistant_state():
                                return (
                                    input_ids.clone(),
                                    input_type_ids.clone(),
                                    labels.clone(),
                                    loss_weights.clone(),
                                    list(env_stream),
                                    list(assist_stream),
                                    list(n_time_blocks),
                                    list(tts_features),
                                    list(sent_lens),
                                    fs,
                                )

                            def restore_assistant_state(state):
                                return (
                                    state[0],
                                    state[1],
                                    state[2],
                                    state[3],
                                    list(state[4]),
                                    list(state[5]),
                                    list(state[6]),
                                    list(state[7]),
                                    list(state[8]),
                                    state[9],
                                )

                            def restore_last_assistant_state():
                                assert last_assistant_state is not None, "single audio longer than 40s before first assistant checkpoint"
                                return restore_assistant_state(last_assistant_state)

                            def assistant_state_too_long():
                                return sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 1

                            def single_audio_too_long(audio, sampling_rate):
                                return audio.shape[1] / sampling_rate > 40

                            def load_mono_audio(path):
                                audio, sampling_rate = torchaudio.load(path)
                                if sampling_rate != 16000:
                                    audio = torchaudio.transforms.Resample(sampling_rate, 16000)(audio)
                                    sampling_rate = 16000
                                return audio[:1].contiguous(), sampling_rate

                            def add_user_header():
                                nonlocal input_ids, input_type_ids, labels, loss_weights

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                            def add_user_audio(turn):
                                nonlocal input_ids, input_type_ids, labels, loss_weights, fs

                                audio, fs = load_mono_audio(turn["user_path"])
                                if single_audio_too_long(audio, fs):
                                    return False

                                n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                n_time_blocks.append(n_time_block)

                                env_stream.append(audio)
                                assist_stream.append(torch.zeros_like(audio))

                                for _ in range(n_time_block - 1):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                    labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                return True

                            def assistant_clauses(turn):
                                sentences = turn["assistant_sentences"]
                                paths = turn["assistant_path"]
                                assert isinstance(sentences, list) and isinstance(paths, list), "assistant_sentences and assistant_path must be lists"
                                assert len(sentences) == len(paths) and len(sentences) > 0, "assistant clauses are empty or mismatched"

                                clauses = []
                                for clause_idx, (sent, path) in enumerate(zip(sentences, paths)):
                                    assert len(sent) > 0, "assistant text is empty"
                                    if clause_idx < len(sentences) - 1:
                                        if self.add_clause_sep_token:
                                            sent += self.tokenizer.clause_sep_token
                                    else:
                                        sent += "<|eot_id|>"
                                    sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    clauses.append((sent_tokens["input_ids"][0], path))
                                return clauses

                            def add_assistant_clauses(turn):
                                nonlocal input_ids, input_type_ids, labels, loss_weights, fs

                                clauses = assistant_clauses(turn)
                                loaded_clauses = []
                                for clause_ids, path in clauses:
                                    audio, fs = load_mono_audio(path)
                                    loaded_clauses.append((clause_ids, audio))
                                full_audio = torch.cat([audio for _, audio in loaded_clauses], dim=1)
                                if single_audio_too_long(full_audio, fs):
                                    return False

                                clause_use_tts_training = [True] * len(loaded_clauses)
                                if self.speech_synthesizer_type == "cosy":
                                    clause_use_tts_training = [
                                        audio.shape[1] / fs <= 25
                                        for _, audio in loaded_clauses
                                    ]

                                first_clause = True
                                for clause_idx, (cur_answer_text_input_ids, audio) in enumerate(loaded_clauses):
                                    assert len(cur_answer_text_input_ids) > 0, "answer is empty"

                                    use_tts_training = clause_use_tts_training[clause_idx]
                                    if self.speech_synthesizer_type == "cosy":
                                        if use_tts_training:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                            tts_features.append(
                                                (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                            )

                                        if self.num_text_tokens == 2:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                            )
                                        else:
                                            audio = torch.cat(
                                                (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                            )

                                        if use_tts_training:
                                            sent_lens.append(len(cur_answer_text_input_ids))

                                    cur_n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(cur_n_time_block)

                                    env_stream.append(audio * echo_ratio)
                                    assist_stream.append(audio)

                                    text_idx = 0 if first_clause else 1
                                    time_idx = 0
                                    while text_idx < len(cur_answer_text_input_ids):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if first_clause and text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        answer_input_slice = cur_answer_text_input_ids[max(text_idx - 1, 0): text_idx + self.num_text_tokens - 1]
                                        answer_label_slice = cur_answer_text_input_ids[text_idx: text_idx + self.num_text_tokens]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_input_slice))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if use_tts_training:
                                            if text_idx == 0:
                                                cur_input_type_ids[-answer_input_slice.shape[0] - 1:] = 1
                                            elif answer_input_slice.shape[0] > 0:
                                                cur_input_type_ids[-answer_input_slice.shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))

                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_label_slice))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_label_slice))
                                        else:
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_label_slice))
                                        labels = torch.cat((labels, cur_labels))

                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    n_used_time_block = time_idx
                                    assert n_used_time_block < cur_n_time_block, "too long answer"

                                    if len(input_ids) == len(labels) - 1:
                                        cur_text = self.tokenizer.audio_pad_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))
                                    else:
                                        input_type_ids[-1] = 0

                                    input_ids = input_ids[:-1]
                                    input_type_ids = input_type_ids[:-1]
                                    audio_pad_tokens = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    last_answer_token = cur_answer_text_input_ids[-1:].to(input_ids.dtype)
                                    for time_idx in range(n_used_time_block, cur_n_time_block):
                                        is_final_speak_block = clause_idx == len(loaded_clauses) - 1 and time_idx == cur_n_time_block - 1
                                        if self.add_end_of_speech and is_final_speak_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|end_of_speech|>" + self.tokenizer.think_token
                                            cur_text_input_ids = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        elif time_idx == n_used_time_block:
                                            cur_text_input_ids = torch.cat((audio_pad_tokens, last_answer_token))
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_input_ids = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_text_input_ids)
                                        if (
                                            clause_idx < len(loaded_clauses) - 1
                                            and time_idx == cur_n_time_block - 1
                                            and clause_use_tts_training[clause_idx + 1]
                                        ):
                                            cur_input_type_ids[len(cur_text_input_ids) - 1] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))

                                        if self.add_end_of_speech and is_final_speak_block:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * (self.num_audio_embs + 1) + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        elif is_final_speak_block:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        elif clause_idx < len(loaded_clauses) - 1 and time_idx == cur_n_time_block - 1:
                                            next_answer_ids = loaded_clauses[clause_idx + 1][0]
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), next_answer_ids[:1].to(labels.dtype)))
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    first_clause = False

                                add_user_header()
                                return True

                            def add_barge_in_assistant_clauses(last_turn, turn):
                                nonlocal input_ids, input_type_ids, labels, loss_weights, fs

                                clauses = assistant_clauses(last_turn)
                                loaded_clauses = []
                                clause_starts = []
                                clause_ends = []
                                total_audio_len = 0
                                for clause_ids, path in clauses:
                                    clause_audio, fs = load_mono_audio(path)
                                    loaded_clauses.append((clause_ids, clause_audio))
                                    clause_starts.append(total_audio_len)
                                    total_audio_len += clause_audio.shape[1]
                                    clause_ends.append(total_audio_len)

                                audio = torch.cat([clause_audio for _, clause_audio in loaded_clauses], dim=1)
                                if single_audio_too_long(audio, fs):
                                    return False

                                barge_in_audio, fs = load_mono_audio(turn["user_path"])
                                if single_audio_too_long(barge_in_audio, fs):
                                    return False

                                prefix_words = len(turn["prefix"].split())
                                remaining_prefix_words = prefix_words
                                barge_in_sample = 0
                                for sent, (_, clause_audio) in zip(last_turn["assistant_sentences"], loaded_clauses):
                                    clause_words = len(sent.split())
                                    if clause_words <= 0:
                                        continue
                                    if remaining_prefix_words >= clause_words:
                                        barge_in_sample += clause_audio.shape[1]
                                        remaining_prefix_words -= clause_words
                                    else:
                                        barge_in_sample += int(clause_audio.shape[1] * remaining_prefix_words / clause_words)
                                        remaining_prefix_words = 0
                                        break
                                earliest_sample = min(barge_in_sample, audio.shape[1])

                                latest_sample = audio.shape[1] - barge_in_audio.shape[1] - fs
                                if earliest_sample > latest_sample:
                                    if not add_assistant_clauses(last_turn):
                                        return False
                                    return "full"

                                barge_in_sample = random.randint(earliest_sample, latest_sample)
                                barge_in_audio = torch.cat((torch.zeros(1, barge_in_sample), barge_in_audio), dim=1)
                                if self.speech_synthesizer_type == "cosy":
                                    if self.num_text_tokens == 2:
                                        random_time = random.random() * 0.1 + 0.15
                                    else:
                                        random_time = random.random() * 0.2 + 0.3
                                if self.speech_synthesizer_type == "cosy":
                                    pad_len = int(random_time * fs)
                                    audio = torch.cat((torch.zeros(1, pad_len), audio), dim=1)
                                    barge_in_audio = torch.cat((torch.zeros(1, pad_len), barge_in_audio), dim=1)
                                    clause_starts = [
                                        0 if idx == 0 else start + pad_len
                                        for idx, start in enumerate(clause_starts)
                                    ]
                                    clause_ends = [end + pad_len for end in clause_ends]

                                barge_in_shape = min(barge_in_audio.shape[1] + int(0.5 * fs), audio.shape[1])
                                barge_in_audio = torch.cat((barge_in_audio, torch.zeros(1, audio.shape[1] - barge_in_audio.shape[1])), dim=1)
                                included_clause_indices = [
                                    clause_idx
                                    for clause_idx, start in enumerate(clause_starts)
                                    if start < barge_in_shape
                                ]
                                clause_use_tts_training = {}
                                for clause_idx in included_clause_indices:
                                    seg_end = min(clause_ends[clause_idx], barge_in_shape)
                                    use_tts_training = seg_end >= clause_ends[clause_idx]
                                    if self.speech_synthesizer_type == "cosy" and use_tts_training:
                                        clean_clause_audio = loaded_clauses[clause_idx][1]
                                        use_tts_training = clean_clause_audio.shape[1] / fs <= 25
                                    clause_use_tts_training[clause_idx] = use_tts_training

                                first_clause = True
                                for local_idx, clause_idx in enumerate(included_clause_indices):
                                    cur_answer_text_input_ids, _ = loaded_clauses[clause_idx]
                                    seg_start = clause_starts[clause_idx]
                                    seg_end = min(clause_ends[clause_idx], barge_in_shape)
                                    cur_audio = audio[:, seg_start:seg_end]
                                    cur_barge_audio = barge_in_audio[:, seg_start:seg_end]

                                    use_tts_training = clause_use_tts_training[clause_idx]
                                    cosy_speech_token = None
                                    if self.speech_synthesizer_type == "cosy" and use_tts_training:
                                        clean_clause_audio = loaded_clauses[clause_idx][1]
                                        if use_tts_training:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(clean_clause_audio, cpu=True)

                                    cur_n_time_block = math.floor((cur_audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(cur_n_time_block)

                                    env_stream.append(cur_audio * echo_ratio + cur_barge_audio)
                                    assist_stream.append(cur_audio)

                                    text_idx = 0 if first_clause else 1
                                    time_idx = 0
                                    while text_idx < len(cur_answer_text_input_ids) and time_idx < cur_n_time_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        if first_clause and text_idx == 0:
                                            cur_text = ""
                                            time_idx -= 1
                                            cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        answer_input_slice = cur_answer_text_input_ids[max(text_idx - 1, 0): text_idx + self.num_text_tokens - 1]
                                        answer_label_slice = cur_answer_text_input_ids[text_idx: text_idx + self.num_text_tokens]
                                        cur_input_ids = torch.cat((cur_text_input_ids, answer_input_slice))
                                        input_ids = torch.cat((input_ids, cur_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                        if use_tts_training:
                                            if text_idx == 0:
                                                cur_input_type_ids[-answer_input_slice.shape[0] - 1:] = 1
                                            elif answer_input_slice.shape[0] > 0:
                                                cur_input_type_ids[-answer_input_slice.shape[0]:] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))

                                        if text_idx == 0:
                                            if self.diff_shift:
                                                cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_label_slice))
                                            else:
                                                cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_label_slice))
                                        else:
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_label_slice))
                                        labels = torch.cat((labels, cur_labels))

                                        if text_idx == 0:
                                            if self.diff_shift:
                                                loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                        text_idx += self.num_text_tokens
                                        time_idx += 1

                                    if self.speech_synthesizer_type == "cosy" and use_tts_training:
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )
                                        sent_lens.append(min(len(cur_answer_text_input_ids), text_idx))

                                    n_used_time_block = time_idx
                                    if text_idx < len(cur_answer_text_input_ids):
                                        assert len(input_ids) == len(labels) - 1

                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = torch.cat((cur_text_tokens["input_ids"][0], labels[-1:]))
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        add_user_header()
                                        return "overlap"

                                    assert n_used_time_block < cur_n_time_block, "too long answer"
                                    if len(input_ids) == len(labels):
                                        input_ids = input_ids[:-1]
                                        input_type_ids = input_type_ids[:-1]

                                    is_last_included_clause = local_idx == len(included_clause_indices) - 1
                                    for time_idx in range(n_used_time_block, cur_n_time_block):
                                        is_final_speak_block = is_last_included_clause and time_idx == cur_n_time_block - 1
                                        if time_idx == n_used_time_block:
                                            audio_pad_tokens = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_text_input_ids = torch.cat((audio_pad_tokens, cur_answer_text_input_ids[-1:].to(input_ids.dtype)))
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_input_ids = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]

                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        cur_input_type_ids = torch.zeros_like(cur_text_input_ids)
                                        if not is_final_speak_block and time_idx == cur_n_time_block - 1:
                                            next_clause_idx = included_clause_indices[local_idx + 1]
                                            if clause_use_tts_training[next_clause_idx]:
                                                cur_input_type_ids[len(cur_text_input_ids) - 1] = 1
                                        input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))

                                        if is_final_speak_block:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        elif time_idx == cur_n_time_block - 1:
                                            next_clause_idx = included_clause_indices[local_idx + 1]
                                            next_answer_ids = loaded_clauses[next_clause_idx][0]
                                            cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), next_answer_ids[:1].to(labels.dtype)))
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))
                                        else:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                    first_clause = False

                                add_user_header()
                                return "overlap"

                            for n in range(len(conv)):
                                turn = conv[n]
                                barge_in = turn.get("barge_in", False)

                                if barge_in:
                                    assert n > 0, "barge_in is not supported for the first turn"

                                    last_turn = conv[n - 1]
                                    barge_in_result = add_barge_in_assistant_clauses(last_turn, turn)
                                    if not barge_in_result:
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    if assistant_state_too_long():
                                        assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                        add_last = False
                                        break
                                    else:
                                        last_assistant_state = snapshot_assistant_state()

                                    if barge_in_result == "full":
                                        add_last = False
                                        break

                                    if sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 35:
                                        add_last = False
                                        break

                                    audio = torch.zeros(1, int(0.5 * fs))
                                    n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                    n_time_blocks.append(n_time_block)

                                    env_stream.append(audio)
                                    assist_stream.append(torch.zeros_like(audio))

                                    for _ in range(n_time_block - 1):
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                        labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                        loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                elif n == 0:
                                    assert add_user_audio(turn), "single audio longer than 40s before first assistant checkpoint"
                                else:
                                    last_turn = conv[n - 1]
                                    if not add_assistant_clauses(last_turn):
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    if assistant_state_too_long():
                                        assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                        add_last = False
                                        break
                                    last_assistant_state = snapshot_assistant_state()

                                    if sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 35:
                                        add_last = False
                                        break

                                    if not add_user_audio(turn):
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                            if add_last:
                                last_turn = conv[n]
                                if not add_assistant_clauses(last_turn):
                                    input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                    add_last = False

                            if add_last:
                                if assistant_state_too_long():
                                    assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                    input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                else:
                                    last_assistant_state = snapshot_assistant_state()

                            env_stream.append(torch.zeros(1, fs * 1))
                            assist_stream.append(torch.zeros(1, fs * 1))
                            env_stream = torch.cat(env_stream, dim=1)
                            assist_stream = torch.cat(assist_stream, dim=1)

                            if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                env_stream_np = env_stream.squeeze().numpy()
                                noise_idx = random.randint(0, len(noisefilenames) - 1)
                                if random.random() < 0.6:
                                    if random.random() < 0.5:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                else:
                                    env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                            if self.lhotse_fbank:
                                env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                            else:
                                env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                            env_fbank_feature_len = env_fbank_feature.size(0)
                            assist_fbank_feature_len = assist_fbank_feature.size(0)

                            env_fbank_features.append(env_fbank_feature)
                            assist_fbank_features.append(assist_fbank_feature)
                            env_fbank_feature_lens.append(env_fbank_feature_len)
                            assist_fbank_feature_lens.append(assist_fbank_feature_len)

                            n_speech_tokens.append(
                                (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                            )

                            n_speech_tokens[-1] += self.num_audio_embs
                            assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < self.max_audio_len, f"too long audio, {sum(n_speech_tokens) / self.num_audio_embs * self.delta}, {self.max_audio_len}"
                            assert input_ids.shape[0] <= self.max_seq_len, f"too long sequence, {input_ids.shape[0]}, {self.max_seq_len}"

                    elif self.template in ("short", "short_v2"):
                        if self.backbone == "llama3":
                            is_short_v2 = self.template == "short_v2"
                            builder = self._short_new_builder()
                            last_assistant_state = None

                            def append_speak_blocks(*args, **kwargs):
                                add_short_v2_markers = kwargs.pop("add_short_v2_markers", True)
                                if is_short_v2:
                                    return self._short_v2_append_speak_blocks(
                                        *args,
                                        add_short_v2_markers=add_short_v2_markers,
                                        **kwargs,
                                    )
                                return self._short_append_speak_blocks(*args, **kwargs)

                            def append_speak_to_user_blocks(*args, **kwargs):
                                if is_short_v2:
                                    return self._short_v2_append_speak_to_user_blocks(*args, **kwargs)
                                return self._short_append_speak_to_user_blocks(*args, **kwargs)

                            def load_mono_audio(path):
                                audio, sampling_rate = torchaudio.load(path)
                                if sampling_rate != 16000:
                                    audio = torchaudio.transforms.Resample(sampling_rate, 16000)(audio)
                                    sampling_rate = 16000
                                return audio[:1].contiguous(), sampling_rate

                            def current_audio_len():
                                return sum([a.shape[1] for a in env_stream])

                            def current_time_blocks(sampling_rate):
                                return math.floor(current_audio_len() / sampling_rate / self.delta)

                            def snapshot_builder_state():
                                return {
                                    "input_ids": list(builder["input_ids"]),
                                    "input_type_ids": list(builder["input_type_ids"]),
                                    "labels": list(builder["labels"]),
                                    "loss_weights": list(builder["loss_weights"]),
                                    "pending_label": builder["pending_label"],
                                    "pending_weight": builder["pending_weight"],
                                    "suppress_next_think_label": builder["suppress_next_think_label"],
                                }

                            def restore_builder_state(state):
                                return {
                                    "input_ids": list(state["input_ids"]),
                                    "input_type_ids": list(state["input_type_ids"]),
                                    "labels": list(state["labels"]),
                                    "loss_weights": list(state["loss_weights"]),
                                    "pending_label": state["pending_label"],
                                    "pending_weight": state["pending_weight"],
                                    "suppress_next_think_label": state["suppress_next_think_label"],
                                }

                            def snapshot_assistant_state():
                                return (
                                    snapshot_builder_state(),
                                    list(env_stream),
                                    list(assist_stream),
                                    list(n_time_blocks),
                                    list(tts_features),
                                    list(sent_lens),
                                    fs,
                                )

                            def restore_assistant_state(state):
                                return (
                                    restore_builder_state(state[0]),
                                    list(state[1]),
                                    list(state[2]),
                                    list(state[3]),
                                    list(state[4]),
                                    list(state[5]),
                                    state[6],
                                )

                            def restore_last_assistant_state():
                                assert last_assistant_state is not None, "single audio longer than 40s before first assistant checkpoint"
                                return restore_assistant_state(last_assistant_state)

                            def assistant_state_too_long():
                                return current_audio_len() / fs > self.max_audio_len - 1

                            def single_audio_too_long(audio, sampling_rate):
                                return audio.shape[1] / sampling_rate > 40

                            def short_min_speak_audio_blocks(answer_len, initial_text_idx, materialize_final_token_block):
                                n_remaining_text_tokens = answer_len - initial_text_idx
                                starts_after_speak_decision = (
                                    builder["pending_label"] is not None
                                    and int(builder["pending_label"]) == int(self.speak_token_id)
                                )
                                min_text_blocks = math.ceil(n_remaining_text_tokens / self.num_text_tokens)
                                if initial_text_idx > 0:
                                    min_text_blocks = max(min_text_blocks, 1)
                                starts_without_audio = starts_after_speak_decision
                                min_audio_blocks = max(min_text_blocks - 1, 0) if starts_without_audio else min_text_blocks
                                if materialize_final_token_block and n_remaining_text_tokens > 0:
                                    min_audio_blocks += 1
                                if is_short_v2:
                                    min_audio_blocks += 1
                                return min_audio_blocks

                            def short_partial_answer_len(answer_len, n_time_block, initial_text_idx):
                                starts_after_speak_decision = (
                                    builder["pending_label"] is not None
                                    and int(builder["pending_label"]) == int(self.speak_token_id)
                                )
                                reserved_marker_blocks = 0
                                text_audio_blocks = max(int(n_time_block) - 1 - reserved_marker_blocks, 0)
                                max_text_blocks = text_audio_blocks + (1 if starts_after_speak_decision else 0)
                                if max_text_blocks <= 0:
                                    return 0
                                max_remaining_tokens = max_text_blocks * self.num_text_tokens
                                if initial_text_idx > 0:
                                    return min(answer_len, initial_text_idx + max_remaining_tokens)
                                return min(answer_len, max_remaining_tokens)

                            def assistant_clauses(turn):
                                sentences = turn["assistant_sentences"]
                                paths = turn["assistant_path"]
                                assert isinstance(sentences, list) and isinstance(paths, list), "assistant_sentences and assistant_path must be lists"
                                assert len(sentences) == len(paths) and len(sentences) > 0, "assistant clauses are empty or mismatched"

                                clauses = []
                                for clause_idx, (sent, path) in enumerate(zip(sentences, paths)):
                                    assert len(sent) > 0, "assistant text is empty"
                                    if clause_idx < len(sentences) - 1:
                                        if self.add_clause_sep_token:
                                            sent += self.tokenizer.clause_sep_token
                                    else:
                                        sent += "<|eot_id|>"
                                    sent_tokens = self.tokenizer(sent, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    clauses.append((sent_tokens["input_ids"][0], path))
                                return clauses

                            def add_user_audio(turn, is_initial):
                                nonlocal fs

                                audio, fs = load_mono_audio(turn["user_path"])
                                if single_audio_too_long(audio, fs):
                                    return False
                                before_blocks = sum(n_time_blocks)
                                env_stream.append(audio)
                                assist_stream.append(torch.zeros_like(audio))
                                n_time_block = max(current_time_blocks(fs) - before_blocks, 1)
                                assert n_time_block > 1, "short template requires n_time_block > 1 for the listening stage"
                                n_time_blocks.append(n_time_block)

                                if is_initial:
                                    self._short_append_initial_user_blocks(
                                        builder,
                                        n_time_block,
                                        self.speak_token_id,
                                    )
                                else:
                                    self._short_append_user_blocks(
                                        builder,
                                        n_time_block,
                                        self.speak_token_id,
                                        add_user_header=False,
                                    )
                                return True

                            def add_assistant_audio(turn):
                                nonlocal fs

                                clauses = assistant_clauses(turn)
                                loaded_clauses = []
                                for clause_ids, path in clauses:
                                    audio, fs = load_mono_audio(path)
                                    loaded_clauses.append((clause_ids, audio))
                                full_audio = torch.cat([audio for _, audio in loaded_clauses], dim=1)
                                if single_audio_too_long(full_audio, fs):
                                    return False

                                clause_use_tts_training = [True] * len(loaded_clauses)
                                if self.speech_synthesizer_type == "cosy":
                                    clause_use_tts_training = [
                                        audio.shape[1] / fs <= 25
                                        for _, audio in loaded_clauses
                                    ]

                                for clause_idx, (clause_ids, clean_audio) in enumerate(loaded_clauses):
                                    before_blocks = sum(n_time_blocks)
                                    audio = clean_audio
                                    use_tts_training = clause_use_tts_training[clause_idx]

                                    if self.speech_synthesizer_type == "cosy":
                                        if use_tts_training:
                                            cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(clean_audio, cpu=True)
                                            tts_features.append(
                                                (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                            )
                                            sent_lens.append(len(clause_ids))

                                        if self.num_text_tokens == 2:
                                            pad_len = int((random.random() * 0.1 + 0.15) * fs)
                                        else:
                                            pad_len = int((random.random() * 0.2 + 0.3) * fs)
                                        audio = torch.cat((torch.zeros(1, pad_len), audio), dim=1)

                                    env_stream.append(audio * echo_ratio)
                                    assist_stream.append(audio)

                                    n_time_block = max(current_time_blocks(fs) - before_blocks, 1)
                                    n_time_blocks.append(n_time_block)
                                    next_initial_token_id = None
                                    next_initial_use_tts = None
                                    if clause_idx < len(clauses) - 1:
                                        next_initial_token_id = loaded_clauses[clause_idx + 1][0][0]
                                        next_initial_use_tts = clause_use_tts_training[clause_idx + 1]
                                    append_speak_blocks(
                                        builder,
                                        clause_ids,
                                        n_time_block=n_time_block,
                                        final_state_token_id=self.listen_token_id if clause_idx == len(clauses) - 1 else self.speak_token_id,
                                        use_tts=self.speech_synthesizer_type == "cosy" and use_tts_training,
                                        add_assistant_header=clause_idx == 0,
                                        initial_context_token_id=clause_ids[0] if clause_idx > 0 else None,
                                        materialize_final_token_block=True,
                                        require_padding_block=True,
                                        initial_text_idx=1 if clause_idx > 0 else 0,
                                        next_initial_token_id=next_initial_token_id,
                                        next_initial_use_tts=self.speech_synthesizer_type == "cosy" and next_initial_use_tts,
                                        end_with_user_header=clause_idx == len(clauses) - 1,
                                        add_end_of_speech=clause_idx == len(clauses) - 1,
                                    )
                                return True

                            def add_listen_silence(duration):
                                audio = torch.zeros(1, int(duration * fs))
                                before_blocks = sum(n_time_blocks)
                                env_stream.append(audio)
                                assist_stream.append(torch.zeros_like(audio))
                                n_time_block = max(current_time_blocks(fs) - before_blocks, 1)
                                n_time_blocks.append(n_time_block)
                                self._short_append_user_blocks(
                                    builder,
                                    n_time_block,
                                    self.listen_token_id,
                                    add_user_header=False,
                                )

                            def add_barge_in_assistant_clauses(last_turn, turn):
                                nonlocal fs

                                clauses = assistant_clauses(last_turn)
                                loaded_clauses = []
                                clause_starts = []
                                clause_ends = []
                                total_audio_len = 0
                                for clause_ids, path in clauses:
                                    clause_audio, fs = load_mono_audio(path)
                                    loaded_clauses.append((clause_ids, clause_audio))
                                    clause_starts.append(total_audio_len)
                                    total_audio_len += clause_audio.shape[1]
                                    clause_ends.append(total_audio_len)

                                audio = torch.cat([clause_audio for _, clause_audio in loaded_clauses], dim=1)
                                if single_audio_too_long(audio, fs):
                                    return False

                                barge_in_audio, fs = load_mono_audio(turn["user_path"])
                                if single_audio_too_long(barge_in_audio, fs):
                                    return False

                                prefix_words = len(turn["prefix"].split())
                                remaining_prefix_words = prefix_words
                                barge_in_sample = 0
                                for sent, (_, clause_audio) in zip(last_turn["assistant_sentences"], loaded_clauses):
                                    clause_words = len(sent.split())
                                    if clause_words <= 0:
                                        continue
                                    if remaining_prefix_words >= clause_words:
                                        barge_in_sample += clause_audio.shape[1]
                                        remaining_prefix_words -= clause_words
                                    else:
                                        barge_in_sample += int(clause_audio.shape[1] * remaining_prefix_words / clause_words)
                                        remaining_prefix_words = 0
                                        break
                                earliest_sample = min(barge_in_sample, audio.shape[1])

                                latest_sample = audio.shape[1] - barge_in_audio.shape[1] - fs
                                if earliest_sample > latest_sample:
                                    if not add_assistant_audio(last_turn):
                                        return False
                                    return "full"

                                barge_in_sample = random.randint(earliest_sample, latest_sample)
                                barge_in_audio = torch.cat((torch.zeros(1, barge_in_sample), barge_in_audio), dim=1)
                                if self.speech_synthesizer_type == "cosy":
                                    if self.num_text_tokens == 2:
                                        random_time = random.random() * 0.1 + 0.15
                                    else:
                                        random_time = random.random() * 0.2 + 0.3
                                    pad_len = int(random_time * fs)
                                    audio = torch.cat((torch.zeros(1, pad_len), audio), dim=1)
                                    barge_in_audio = torch.cat((torch.zeros(1, pad_len), barge_in_audio), dim=1)
                                    clause_starts = [
                                        0 if idx == 0 else start + pad_len
                                        for idx, start in enumerate(clause_starts)
                                    ]
                                    clause_ends = [end + pad_len for end in clause_ends]

                                barge_in_shape = min(barge_in_audio.shape[1] + int(0.5 * fs), audio.shape[1])
                                barge_in_audio = torch.cat((barge_in_audio, torch.zeros(1, audio.shape[1] - barge_in_audio.shape[1])), dim=1)
                                included_clause_indices = [
                                    clause_idx
                                    for clause_idx, start in enumerate(clause_starts)
                                    if start < barge_in_shape
                                ]
                                assert len(included_clause_indices) > 0, "empty barge-in overlap"

                                clause_use_tts_training = {}
                                clause_audio_complete = {}
                                for clause_idx in included_clause_indices:
                                    seg_end = min(clause_ends[clause_idx], barge_in_shape)
                                    is_complete = seg_end >= clause_ends[clause_idx]
                                    use_tts_training = is_complete
                                    if self.speech_synthesizer_type == "cosy" and use_tts_training:
                                        clean_clause_audio = loaded_clauses[clause_idx][1]
                                        use_tts_training = clean_clause_audio.shape[1] / fs <= 25
                                    clause_audio_complete[clause_idx] = is_complete
                                    clause_use_tts_training[clause_idx] = use_tts_training

                                first_clause = True
                                for local_idx, clause_idx in enumerate(included_clause_indices):
                                    clause_ids, clean_clause_audio = loaded_clauses[clause_idx]
                                    seg_start = clause_starts[clause_idx]
                                    seg_end = min(clause_ends[clause_idx], barge_in_shape)
                                    cur_audio = audio[:, seg_start:seg_end]
                                    cur_barge_audio = barge_in_audio[:, seg_start:seg_end]
                                    if cur_audio.shape[1] <= 0:
                                        continue

                                    before_blocks = sum(n_time_blocks)
                                    env_stream.append(cur_audio * echo_ratio + cur_barge_audio)
                                    assist_stream.append(cur_audio)
                                    n_time_block = max(current_time_blocks(fs) - before_blocks, 1)
                                    n_time_blocks.append(n_time_block)

                                    is_last_included_clause = local_idx == len(included_clause_indices) - 1
                                    is_complete = clause_audio_complete[clause_idx]
                                    use_tts_training = clause_use_tts_training[clause_idx]
                                    if is_complete and self.speech_synthesizer_type == "cosy" and use_tts_training:
                                        cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(clean_clause_audio, cpu=True)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )
                                        sent_lens.append(len(clause_ids))

                                    if is_complete:
                                        next_initial_token_id = None
                                        next_initial_use_tts = None
                                        if not is_last_included_clause:
                                            next_clause_idx = included_clause_indices[local_idx + 1]
                                            next_initial_token_id = loaded_clauses[next_clause_idx][0][0]
                                            next_initial_use_tts = clause_use_tts_training[next_clause_idx]
                                        append_speak_blocks(
                                            builder,
                                            clause_ids,
                                            n_time_block=n_time_block,
                                            final_state_token_id=self.listen_token_id if is_last_included_clause else self.speak_token_id,
                                            use_tts=self.speech_synthesizer_type == "cosy" and use_tts_training,
                                            add_assistant_header=first_clause,
                                            initial_context_token_id=clause_ids[0] if not first_clause else None,
                                            materialize_final_token_block=True,
                                            require_padding_block=True,
                                            initial_text_idx=0 if first_clause else 1,
                                            next_initial_token_id=next_initial_token_id,
                                            next_initial_use_tts=self.speech_synthesizer_type == "cosy" and next_initial_use_tts,
                                            end_with_user_header=is_last_included_clause,
                                            add_short_v2_markers=False,
                                        )
                                        first_clause = False
                                        if is_last_included_clause:
                                            return "overlap"
                                        continue

                                    initial_text_idx = 0 if first_clause else 1
                                    min_full_audio_blocks = short_min_speak_audio_blocks(
                                        len(clause_ids),
                                        initial_text_idx,
                                        materialize_final_token_block=True,
                                    )
                                    if (
                                        (is_short_v2 and min_full_audio_blocks <= n_time_block)
                                        or (not is_short_v2 and min_full_audio_blocks < n_time_block)
                                    ):
                                        append_speak_blocks(
                                            builder,
                                            clause_ids,
                                            n_time_block=n_time_block,
                                            final_state_token_id=self.listen_token_id,
                                            use_tts=False,
                                            add_assistant_header=first_clause,
                                            initial_context_token_id=clause_ids[0] if not first_clause else None,
                                            materialize_final_token_block=True,
                                            require_padding_block=True,
                                            initial_text_idx=initial_text_idx,
                                            end_with_user_header=True,
                                            add_short_v2_markers=False,
                                        )
                                        return "overlap"

                                    partial_len = short_partial_answer_len(len(clause_ids), n_time_block, initial_text_idx)
                                    if partial_len >= len(clause_ids) and len(clause_ids) > max(initial_text_idx, 1):
                                        partial_len = len(clause_ids) - 1

                                    if partial_len <= 0:
                                        append_speak_to_user_blocks(builder, n_time_block)
                                    else:
                                        partial_ids = clause_ids[:partial_len]
                                        append_speak_blocks(
                                            builder,
                                            partial_ids,
                                            n_time_block=n_time_block,
                                            final_state_token_id=self.listen_token_id,
                                            use_tts=False,
                                            add_assistant_header=first_clause,
                                            initial_context_token_id=partial_ids[0] if not first_clause else None,
                                            materialize_final_token_block=False,
                                            require_padding_block=False,
                                            initial_text_idx=0 if first_clause else min(1, len(partial_ids)),
                                            end_with_user_header=True,
                                            add_short_v2_markers=False,
                                        )
                                    return "overlap"

                                append_speak_to_user_blocks(builder, 1)
                                return "overlap"

                            assert len(conv) > 0, "empty conversation"
                            fs = 16000
                            for n in range(len(conv)):
                                turn = conv[n]
                                barge_in = turn.get("barge_in", False)

                                if barge_in:
                                    assert n > 0, "barge_in is not supported for the first turn"

                                    last_turn = conv[n - 1]
                                    barge_in_result = add_barge_in_assistant_clauses(last_turn, turn)
                                    if not barge_in_result:
                                        builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    if assistant_state_too_long():
                                        assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                        builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                        add_last = False
                                        break
                                    else:
                                        last_assistant_state = snapshot_assistant_state()

                                    if barge_in_result == "full":
                                        add_last = False
                                        break

                                    if current_audio_len() / fs > self.max_audio_len - 35:
                                        add_last = False
                                        break

                                    add_listen_silence(0.5)

                                elif n == 0:
                                    assert add_user_audio(turn, is_initial=True), "single audio longer than 40s before first assistant checkpoint"
                                else:
                                    last_turn = conv[n - 1]
                                    if not add_assistant_audio(last_turn):
                                        builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    if assistant_state_too_long():
                                        assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                        builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                        add_last = False
                                        break
                                    last_assistant_state = snapshot_assistant_state()

                                    if current_audio_len() / fs > self.max_audio_len - 35:
                                        add_last = False
                                        break

                                    if not add_user_audio(turn, is_initial=False):
                                        builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                            if add_last:
                                last_turn = conv[n]
                                if not add_assistant_audio(last_turn):
                                    builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                    add_last = False

                            if add_last:
                                if assistant_state_too_long():
                                    assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                    builder, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                else:
                                    last_assistant_state = snapshot_assistant_state()

                            env_stream.append(torch.zeros(1, fs * 1))
                            assist_stream.append(torch.zeros(1, fs * 1))
                            if is_short_v2:
                                input_ids, input_type_ids, labels, loss_weights = self._short_v2_finalize_builder(builder)
                            else:
                                input_ids, input_type_ids, labels, loss_weights = self._short_finalize_builder(builder)
                            if self.speech_synthesizer_type == "cosy":
                                assert int((input_type_ids == 1).sum().item()) == sum(sent_lens)

                            env_stream = torch.cat(env_stream, dim=1)
                            assist_stream = torch.cat(assist_stream, dim=1)

                            if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                env_stream_np = env_stream.squeeze().numpy()
                                noise_idx = random.randint(0, len(noisefilenames) - 1)
                                if random.random() < 0.6:
                                    if random.random() < 0.5:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                else:
                                    env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                            if self.lhotse_fbank:
                                env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                            else:
                                env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                            env_fbank_feature_len = env_fbank_feature.size(0)
                            assist_fbank_feature_len = assist_fbank_feature.size(0)

                            env_fbank_features.append(env_fbank_feature)
                            assist_fbank_features.append(assist_fbank_feature)
                            env_fbank_feature_lens.append(env_fbank_feature_len)
                            assist_fbank_feature_lens.append(assist_fbank_feature_len)

                            n_speech_tokens.append(
                                (input_ids == self.audio_pad_token_id).sum().item()
                            )
                            assert sum(n_speech_tokens) / self.num_audio_embs * self.delta < self.max_audio_len, f"too long audio, {sum(n_speech_tokens) / self.num_audio_embs * self.delta}, {self.max_audio_len}"
                            assert input_ids.shape[0] <= self.max_seq_len, f"too long sequence, {input_ids.shape[0]}, {self.max_seq_len}"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], self.max_audio_len * 100 - env_fbank_features.shape[1], env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], self.max_audio_len * 100 - assist_fbank_features.shape[1], assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

            elif task in ("conv_v2", "conv_ttt"):
                try:
                    assert not self.turn_wise_encode, "turn_wise_encode is not supported for conv_v2"

                    total_speech_tokens = 0
                    add_last = True

                    conv = item["text"]

                    if self.template == "default":
                        if self.backbone == "llama3":
                            cur_text = "<|begin_of_text|>" + self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                            input_ids = cur_text_tokens["input_ids"][0]
                            input_type_ids = torch.zeros_like(input_ids)
                            labels = torch.full_like(input_ids, -100)
                            loss_weights = torch.ones_like(input_ids).float()
                            last_assistant_state = None

                            def snapshot_assistant_state():
                                return (
                                    input_ids.clone(),
                                    input_type_ids.clone(),
                                    labels.clone(),
                                    loss_weights.clone(),
                                    list(env_stream),
                                    list(assist_stream),
                                    list(n_time_blocks),
                                    list(tts_features),
                                    list(sent_lens),
                                    fs,
                                )

                            def restore_assistant_state(state):
                                return (
                                    state[0],
                                    state[1],
                                    state[2],
                                    state[3],
                                    list(state[4]),
                                    list(state[5]),
                                    list(state[6]),
                                    list(state[7]),
                                    list(state[8]),
                                    state[9],
                                )

                            def restore_last_assistant_state():
                                assert last_assistant_state is not None, "single audio longer than 40s before first assistant checkpoint"
                                return restore_assistant_state(last_assistant_state)

                            def assistant_state_too_long():
                                return task != "conv_ttt" and sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 1

                            def single_audio_too_long(audio, sampling_rate):
                                return task != "conv_ttt" and audio.shape[1] / sampling_rate > 40

                            for n in range(len(conv)):
                                turn = conv[n]
                                barge_in = turn.get("barge_in", False)
                                
                                if barge_in:
                                    assert n > 0, "barge_in is not supported for the first turn"

                                    last_turn = conv[n - 1]
                                    audio, fs = torchaudio.load(last_turn["assistant_path"])
                                    if fs != 16000:
                                        audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                        fs = 16000
                                    audio = audio[:1].contiguous()
                                    if single_audio_too_long(audio, fs):
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    barge_in_audio, fs = torchaudio.load(turn["user_path"])
                                    if fs != 16000:
                                        barge_in_audio = torchaudio.transforms.Resample(fs, 16000)(barge_in_audio)
                                        fs = 16000
                                    barge_in_audio = barge_in_audio[:1].contiguous()
                                    if single_audio_too_long(barge_in_audio, fs):
                                        input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                        add_last = False
                                        break

                                    assert len(last_turn["assistant"]) > 0, "assistant text is empty"
                                    answer_text = last_turn["assistant"] + "<|eot_id|>"
                                    answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                    earliest_time = (len(turn["prefix"].split()) / len(last_turn["assistant"].split()) + 0.1) * audio.shape[1] / fs
                                    if earliest_time + barge_in_audio.shape[1] / fs > audio.shape[1] / fs - 1:
                                        use_tts_training = True
                                        if self.speech_synthesizer_type == "cosy":
                                            use_tts_training = audio.shape[1] / fs <= 25
                                            if use_tts_training:
                                                cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                                tts_features.append(
                                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                                )

                                            if self.num_text_tokens == 2:
                                                audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                                )
                                            else:
                                                audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                                )

                                            if use_tts_training:
                                                sent_lens.append(len(answer_text_input_ids))

                                        n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                        n_time_blocks.append(n_time_block)

                                        env_stream.append(audio * echo_ratio)
                                        assist_stream.append(audio)

                                        text_idx = 0
                                        time_idx = 0
                                        while text_idx < len(answer_text_input_ids):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                            if text_idx == 0:
                                                cur_text = ""
                                                time_idx -= 1
                                                cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                            cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                            input_ids = torch.cat((input_ids, cur_input_ids))
                                            cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                            if use_tts_training:
                                                if text_idx == 0:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                                else:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                            input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                                else:
                                                    cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            labels = torch.cat((labels, cur_labels))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                                else:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                            text_idx += self.num_text_tokens
                                            time_idx += 1

                                        n_used_time_block = time_idx
                                        assert n_used_time_block < n_time_block, "too long answer"

                                        if len(input_ids) == len(labels):
                                            input_ids = input_ids[:-1]
                                            input_type_ids = input_type_ids[:-1]

                                        for time_idx in range(n_used_time_block, n_time_block):
                                            if time_idx == n_used_time_block:
                                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                            else:
                                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                            input_ids = torch.cat((input_ids, cur_text_input_ids))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                            if time_idx == n_time_block - 1:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                            else:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if self.diff_shift:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:self.num_audio_embs] = -100
                                            cur_labels[-3:] = -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                        labels = torch.cat((labels, cur_labels))

                                        if assistant_state_too_long():
                                            assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                        else:
                                            last_assistant_state = snapshot_assistant_state()

                                        add_last = False
                                        break

                                    else:
                                        barge_in_time = random.random() * (audio.shape[1] / fs - 1 - earliest_time - barge_in_audio.shape[1] / fs) + earliest_time
                                        barge_in_audio = torch.cat((torch.zeros(1, int(barge_in_time * fs)), barge_in_audio), dim=1)

                                        use_tts_training = True
                                        if self.speech_synthesizer_type == "cosy":
                                            cosy_audio = audio[:, :barge_in_audio.shape[1]]
                                            use_tts_training = cosy_audio.shape[1] / fs <= 25
                                            if use_tts_training:
                                                cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(cosy_audio, cpu=True)
                                                tts_features.append(
                                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                                )

                                            if self.num_text_tokens == 2:
                                                random_time = random.random() * 0.1 + 0.15
                                                audio = torch.cat(
                                                    (torch.zeros(1, int(random_time * fs)), audio), dim=1
                                                )
                                                barge_in_audio = torch.cat(
                                                    (torch.zeros(1, int(random_time * fs)), barge_in_audio), dim=1
                                                )
                                            else:
                                                random_time = random.random() * 0.2 + 0.3
                                                audio = torch.cat(
                                                    (torch.zeros(1, int(random_time * fs)), audio), dim=1
                                                )
                                                barge_in_audio = torch.cat(
                                                    (torch.zeros(1, int(random_time * fs)), barge_in_audio), dim=1
                                                )

                                        n_time_block = math.floor((barge_in_audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                        n_time_blocks.append(n_time_block)

                                        barge_in_shape = barge_in_audio.shape[1] + int(0.5 * fs)
                                        barge_in_audio = torch.cat((barge_in_audio, torch.zeros(1, audio.shape[1] - barge_in_audio.shape[1])), dim=1)
                                        env_stream.append((audio * echo_ratio + barge_in_audio)[:, :barge_in_shape])
                                        assist_stream.append(audio[:, :barge_in_shape])

                                        text_idx = 0
                                        time_idx = 0
                                        while (text_idx < len(answer_text_input_ids) and time_idx < n_time_block):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                            if text_idx == 0:
                                                cur_text = ""
                                                time_idx -= 1
                                                cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                            cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                            input_ids = torch.cat((input_ids, cur_input_ids))
                                            cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                            if use_tts_training:
                                                if text_idx == 0:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                                else:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                            input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                                else:
                                                    cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            labels = torch.cat((labels, cur_labels))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                                else:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                            text_idx += self.num_text_tokens
                                            time_idx += 1

                                        if self.speech_synthesizer_type == "cosy" and use_tts_training:
                                            sent_lens.append(min(len(answer_text_input_ids), text_idx))

                                        n_used_time_block = time_idx
                                        if text_idx < len(answer_text_input_ids):
                                            assert len(input_ids) == len(labels) - 1
                                            
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = torch.cat((cur_text_tokens["input_ids"][0], labels[-1:]))
                                            input_ids = torch.cat((input_ids, cur_text_input_ids))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:-1] = -100
                                            labels = torch.cat((labels, cur_labels))
                                            loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                        else:
                                            if len(input_ids) == len(labels):
                                                input_ids = input_ids[:-1]
                                                input_type_ids = input_type_ids[:-1]

                                            for time_idx in range(n_used_time_block, n_time_block):
                                                if time_idx == n_used_time_block:
                                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                                else:
                                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                                cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                                if time_idx == n_time_block - 1:
                                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                    cur_labels[:-1] = -100
                                                    labels = torch.cat((labels, cur_labels))
                                                    loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                                else:
                                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                    cur_labels[:-1] = -100
                                                    labels = torch.cat((labels, cur_labels))
                                                    loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if self.diff_shift:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:self.num_audio_embs] = -100
                                            cur_labels[-3:] = -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                        labels = torch.cat((labels, cur_labels))

                                        if assistant_state_too_long():
                                            assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                            add_last = False
                                            break
                                        last_assistant_state = snapshot_assistant_state()

                                        if task != "conv_ttt" and sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 35:
                                            add_last = False
                                            break

                                        audio = torch.zeros(1, int(0.5 * fs))
                                        n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                        n_time_blocks.append(n_time_block)

                                        env_stream.append(audio)
                                        assist_stream.append(torch.zeros_like(audio))

                                        for _ in range(n_time_block - 1):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                            labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                else:
                                    if n == 0:
                                        audio, fs = torchaudio.load(turn["user_path"])
                                        if fs != 16000:
                                            audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                            fs = 16000
                                        audio = audio[:1].contiguous()
                                        if single_audio_too_long(audio, fs):
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                            add_last = False
                                            break

                                        n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                        n_time_blocks.append(n_time_block)

                                        env_stream.append(audio)
                                        assist_stream.append(torch.zeros_like(audio))

                                        for _ in range(n_time_block - 1):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                            labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                                    else:
                                        last_turn = conv[n - 1]
                                        audio, fs = torchaudio.load(last_turn["assistant_path"])
                                        if fs != 16000:
                                            audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                            fs = 16000
                                        audio = audio[:1].contiguous()
                                        if single_audio_too_long(audio, fs):
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                            add_last = False
                                            break

                                        assert len(last_turn["assistant"]) > 0, "assistant text is empty"
                                        answer_text = last_turn["assistant"] + "<|eot_id|>"
                                        answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                        use_tts_training = True
                                        if self.speech_synthesizer_type == "cosy":
                                            use_tts_training = audio.shape[1] / fs <= 25
                                            if use_tts_training:
                                                cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                                tts_features.append(
                                                    (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                                )

                                            if self.num_text_tokens == 2:
                                                audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                                )
                                            else:
                                                audio = torch.cat(
                                                    (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                                )

                                            if use_tts_training:
                                                sent_lens.append(len(answer_text_input_ids))

                                        n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                        n_time_blocks.append(n_time_block)

                                        env_stream.append(audio * echo_ratio)
                                        assist_stream.append(audio)

                                        text_idx = 0
                                        time_idx = 0
                                        while text_idx < len(answer_text_input_ids):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                            if text_idx == 0:
                                                cur_text = ""
                                                time_idx -= 1
                                                cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                            cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                            input_ids = torch.cat((input_ids, cur_input_ids))
                                            cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                            if use_tts_training:
                                                if text_idx == 0:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                                else:
                                                    cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                            input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                                else:
                                                    cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            else:
                                                cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                            labels = torch.cat((labels, cur_labels))
                                            if text_idx == 0:
                                                if self.diff_shift:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                                else:
                                                    loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                            else:
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                            text_idx += self.num_text_tokens
                                            time_idx += 1

                                        n_used_time_block = time_idx
                                        assert n_used_time_block < n_time_block, "too long answer"

                                        if len(input_ids) == len(labels):
                                            input_ids = input_ids[:-1]
                                            input_type_ids = input_type_ids[:-1]

                                        for time_idx in range(n_used_time_block, n_time_block):
                                            is_final_speak_block = time_idx == n_time_block - 1
                                            if self.add_end_of_speech and is_final_speak_block:
                                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|end_of_speech|>" + self.tokenizer.think_token
                                            else:
                                                if time_idx == n_used_time_block:
                                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                                else:
                                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                            input_ids = torch.cat((input_ids, cur_text_input_ids))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                            if self.add_end_of_speech and is_final_speak_block:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * (self.num_audio_embs + 1) + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                            elif is_final_speak_block:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                            else:
                                                cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                                cur_labels[:-1] = -100
                                                labels = torch.cat((labels, cur_labels))
                                                loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                        cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                        cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                        input_ids = torch.cat((input_ids, cur_text_input_ids))
                                        input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                        if self.diff_shift:
                                            cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                            cur_labels[:self.num_audio_embs] = -100
                                            cur_labels[-3:] = -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                        else:
                                            cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                            loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                        labels = torch.cat((labels, cur_labels))

                                        if assistant_state_too_long():
                                            assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                            add_last = False
                                            break
                                        last_assistant_state = snapshot_assistant_state()

                                        if task != "conv_ttt" and sum([a.shape[1] for a in env_stream]) / fs > self.max_audio_len - 35:
                                            add_last = False
                                            break

                                        audio, fs = torchaudio.load(turn["user_path"])
                                        if fs != 16000:
                                            audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                            fs = 16000
                                        audio = audio[:1].contiguous()
                                        if single_audio_too_long(audio, fs):
                                            input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                            add_last = False
                                            break

                                        n_time_block = math.ceil((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks) # [Yu] check before release
                                        n_time_blocks.append(n_time_block)

                                        env_stream.append(audio)
                                        assist_stream.append(torch.zeros_like(audio))

                                        for _ in range(n_time_block - 1):
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                            cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                            input_ids = torch.cat((input_ids, cur_text_tokens["input_ids"][0]))
                                            input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_tokens["input_ids"][0])))
                                            labels = torch.cat((labels, cur_text_tokens["input_ids"][0][-1:], torch.full((self.num_audio_embs,), -100)))
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.think_loss_weight, torch.ones(self.num_audio_embs).float()))

                            if add_last:
                                last_turn = conv[n]
                                audio, fs = torchaudio.load(last_turn["assistant_path"])
                                if fs != 16000:
                                    audio = torchaudio.transforms.Resample(fs, 16000)(audio)
                                    fs = 16000
                                audio = audio[:1].contiguous()
                                if single_audio_too_long(audio, fs):
                                    input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_last_assistant_state()
                                    add_last = False

                            if add_last:
                                assert len(last_turn["assistant"]) > 0, "assistant text is empty"
                                answer_text = last_turn["assistant"] + "<|eot_id|>"
                                answer_text_tokens = self.tokenizer(answer_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                answer_text_input_ids = answer_text_tokens["input_ids"][0]

                                use_tts_training = True
                                if self.speech_synthesizer_type == "cosy":
                                    use_tts_training = audio.shape[1] / fs <= 25
                                    if use_tts_training:
                                        cosy_speech_token = self.cosyvoice.frontend._extract_speech_token(audio, cpu=True)
                                        tts_features.append(
                                            (cosy_speech_token["speech_token"], cosy_speech_token["speech_token_len"])
                                        )

                                    if self.num_text_tokens == 2:
                                        audio = torch.cat(
                                            (torch.zeros(1, int((random.random() * 0.1 + 0.15) * fs)), audio), dim=1
                                        )
                                    else:
                                        audio = torch.cat(
                                            (torch.zeros(1, int((random.random() * 0.2 + 0.3) * fs)), audio), dim=1
                                        )

                                    if use_tts_training:
                                        sent_lens.append(len(answer_text_input_ids))

                                n_time_block = math.floor((audio.shape[1] + sum([a.shape[1] for a in env_stream])) / fs / self.delta) - sum(n_time_blocks)
                                n_time_blocks.append(n_time_block)

                                env_stream.append(audio * echo_ratio)
                                assist_stream.append(audio)

                                text_idx = 0
                                time_idx = 0
                                while text_idx < len(answer_text_input_ids):
                                    cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs
                                    if text_idx == 0:
                                        cur_text = ""
                                        time_idx -= 1
                                        cur_text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                    cur_input_ids = torch.cat((cur_text_input_ids, answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1]))
                                    input_ids = torch.cat((input_ids, cur_input_ids))
                                    cur_input_type_ids = torch.zeros_like(cur_input_ids)
                                    if use_tts_training:
                                        if text_idx == 0:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]-1:] = 1
                                        else:
                                            cur_input_type_ids[-answer_text_input_ids[max(text_idx-1, 0): text_idx+self.num_text_tokens-1].shape[0]:] = 1
                                    input_type_ids = torch.cat((input_type_ids, cur_input_type_ids))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            cur_labels = torch.cat((cur_text_input_ids[:2], torch.full_like(cur_text_input_ids[2:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                        else:
                                            cur_labels = torch.cat((cur_text_input_ids[:1], torch.full_like(cur_text_input_ids[1:], -100), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    else:
                                        cur_labels = torch.cat((torch.full((self.num_audio_embs,), -100).to(labels.dtype), answer_text_input_ids[text_idx: text_idx+self.num_text_tokens]))
                                    labels = torch.cat((labels, cur_labels))
                                    if text_idx == 0:
                                        if self.diff_shift:
                                            loss_weights = torch.cat((loss_weights, torch.ones(2).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 2).float()))
                                        else:
                                            loss_weights = torch.cat((loss_weights, torch.ones(1).float() * self.shift_loss_weight, torch.ones(cur_labels.shape[0] - 1).float()))
                                    else:
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float()))

                                    text_idx += self.num_text_tokens
                                    time_idx += 1

                                n_used_time_block = time_idx
                                assert n_used_time_block < n_time_block, "too long answer"

                                if len(input_ids) == len(labels):
                                    input_ids = input_ids[:-1]
                                    input_type_ids = input_type_ids[:-1]

                                for time_idx in range(n_used_time_block, n_time_block):
                                    is_final_speak_block = time_idx == n_time_block - 1
                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|end_of_speech|>" + self.tokenizer.think_token
                                    else:
                                        if time_idx == n_used_time_block:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|eot_id|>"
                                        else:
                                            cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token
                                    cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                    cur_text_input_ids = cur_text_tokens["input_ids"][0]

                                    input_ids = torch.cat((input_ids, cur_text_input_ids))
                                    input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                    if self.add_end_of_speech and is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * (self.num_audio_embs + 1) + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    elif is_final_speak_block:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.shift_loss_weight))
                                    else:
                                        cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + self.tokenizer.think_token, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                        cur_labels[:-1] = -100
                                        labels = torch.cat((labels, cur_labels))
                                        loss_weights = torch.cat((loss_weights, torch.ones(cur_labels.shape[0]).float() * self.think_loss_weight))

                                cur_text = self.tokenizer.audio_pad_token * self.num_audio_embs + "<|start_header_id|>user<|end_header_id|>\n\n<|eot_id|>"
                                cur_text_tokens = self.tokenizer(cur_text, padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")
                                cur_text_input_ids = cur_text_tokens["input_ids"][0]
                                input_ids = torch.cat((input_ids, cur_text_input_ids))
                                input_type_ids = torch.cat((input_type_ids, torch.zeros_like(cur_text_input_ids)))

                                if self.diff_shift:
                                    cur_labels = self.tokenizer(self.tokenizer.audio_pad_token * self.num_audio_embs + "user<|end_header_id|>\n\n<|eot_id|>", padding=False, return_token_type_ids=False, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                                    cur_labels[:self.num_audio_embs] = -100
                                    cur_labels[-3:] = -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float() * self.shift_loss_weight))
                                else:
                                    cur_labels = torch.ones(self.num_audio_embs + 4, dtype=labels.dtype) * -100
                                    loss_weights = torch.cat((loss_weights, torch.ones_like(cur_labels).float()))
                                labels = torch.cat((labels, cur_labels))

                                if assistant_state_too_long():
                                    assert last_assistant_state is not None, "too long audio before first assistant checkpoint"
                                    input_ids, input_type_ids, labels, loss_weights, env_stream, assist_stream, n_time_blocks, tts_features, sent_lens, fs = restore_assistant_state(last_assistant_state)
                                else:
                                    last_assistant_state = snapshot_assistant_state()

                            if not self.turn_wise_encode:
                                env_stream.append(torch.zeros(1, fs * 1))
                                assist_stream.append(torch.zeros(1, fs * 1))
                                env_stream = torch.cat(env_stream, dim=1)
                                assist_stream = torch.cat(assist_stream, dim=1)

                                if self.rev_noise_ratio > 0. and random.random() < self.rev_noise_ratio:
                                    env_stream_np = env_stream.squeeze().numpy()
                                    noise_idx = random.randint(0, len(noisefilenames) - 1)
                                    if random.random() < 0.6:
                                        if random.random() < 0.5:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=False)
                                        else:
                                            env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=False, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)
                                    else:
                                        env_stream_np = mix_noise(env_stream_np, noise_idx, add_rev=True, add_noise=True, ref_clean=(env_stream + (1 - echo_ratio) * assist_stream).squeeze().numpy() if echo_ratio < 1. else None)

                                    env_stream = torch.from_numpy(env_stream_np).unsqueeze(0).float()

                                if self.lhotse_fbank:
                                    env_fbank_feature = self.fbank.extract(env_stream.squeeze(), sampling_rate=fs)
                                    assist_fbank_feature = self.fbank.extract(assist_stream.squeeze(), sampling_rate=fs)
                                else:
                                    env_fbank_feature = self.fbank([env_stream.squeeze()])[0]
                                    assist_fbank_feature = self.fbank([assist_stream.squeeze()])[0]
                                env_fbank_feature_len = env_fbank_feature.size(0)
                                assist_fbank_feature_len = assist_fbank_feature.size(0)

                                env_fbank_features.append(env_fbank_feature)
                                assist_fbank_features.append(assist_fbank_feature)
                                env_fbank_feature_lens.append(env_fbank_feature_len)
                                assist_fbank_feature_lens.append(assist_fbank_feature_len)

                                n_speech_tokens.append(
                                    (input_ids == self.audio_pad_token_id).sum().item() - self.num_audio_embs
                                )

                                env_stream = []
                                assist_stream = []
                                n_time_blocks = []
                            
                            attention_mask = torch.ones_like(input_ids)

                            n_speech_tokens[-1] += self.num_audio_embs
                            assert task == "conv_ttt" or sum(n_speech_tokens) / self.num_audio_embs * self.delta < self.max_audio_len, f"too long audio, {sum(n_speech_tokens) / self.num_audio_embs * self.delta}, {self.max_audio_len}"
                            assert input_ids.shape[0] <= self.max_seq_len, f"too long sequence, {input_ids.shape[0]}, {self.max_seq_len}"

                    input_len = input_ids.shape[0]
                    input_ids = torch.cat((input_ids, torch.zeros((self.max_seq_len - input_ids.shape[0],), dtype=torch.long)))
                    attention_mask = torch.ones_like(input_ids)
                    input_type_ids = torch.cat((input_type_ids, torch.zeros((self.max_seq_len - input_type_ids.shape[0],), dtype=torch.long)))
                    labels = torch.cat((labels, torch.full((self.max_seq_len - labels.shape[0],), -100)))
                    loss_weights = torch.cat((loss_weights, torch.ones((self.max_seq_len - loss_weights.shape[0],)).float()))

                    env_fbank_features = pad_sequence(env_fbank_features, batch_first=True, padding_value=0)
                    assist_fbank_features = pad_sequence(assist_fbank_features, batch_first=True, padding_value=0)

                    env_fbank_features = torch.cat((env_fbank_features, torch.zeros((env_fbank_features.shape[0], max(0, self.max_audio_len * 100 - env_fbank_features.shape[1]), env_fbank_features.shape[2]))), dim=1)
                    assist_fbank_features = torch.cat((assist_fbank_features, torch.zeros((assist_fbank_features.shape[0], max(0, self.max_audio_len * 100 - assist_fbank_features.shape[1]), assist_fbank_features.shape[2]))), dim=1)

                    env_fbank_feature_lens = torch.tensor(env_fbank_feature_lens, dtype=torch.long)
                    assist_fbank_feature_lens = torch.tensor(assist_fbank_feature_lens, dtype=torch.long)

                    sample = {}
                    sample["input_ids"] = input_ids
                    sample["attention_mask"] = attention_mask
                    sample["input_type_ids"] = input_type_ids
                    sample["labels"] = labels
                    sample["loss_weights"] = loss_weights
                    sample["env_fbank_features"] = env_fbank_features
                    sample["env_fbank_feature_lens"] = env_fbank_feature_lens
                    sample["assist_fbank_features"] = assist_fbank_features
                    sample["assist_fbank_feature_lens"] = assist_fbank_feature_lens
                    sample["n_speech_tokens"] = n_speech_tokens
                    sample["tts_features"] = tts_features
                    sample["sent_lens"] = sent_lens
                    sample["input_len"] = input_len

                    return self._finalize_sample(sample)

                except Exception as e:
                    print(e)
                    import traceback
                    traceback.print_exc()
                    index += 1
                    index = index % len(self.data)
                    continue

"""Learning-rate groups for opt-in adapter and residual-alpha ablations."""
from ..integration.speech_adapter import is_speech_adapter_parameter


def parameter_groups(model, decay_names, training):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate = training.outer_learning_rate
        decay = training.weight_decay if name in decay_names else 0.0
        if is_speech_adapter_parameter(name) and training.train_speech_adapter:
            rate = training.speech_adapter_learning_rate
        elif name.endswith(("rms_residual_audio_logit_offset", "rms_residual_text_logit_offset")):
            if training.rms_residual_alpha_learning_rate is not None:
                rate = training.rms_residual_alpha_learning_rate
            decay = 0.0
        key = (float(rate), float(decay))
        groups.setdefault(key, []).append(parameter)
    return [dict(params=parameters, lr=rate, initial_lr=rate, weight_decay=decay)
            for (rate, decay), parameters in groups.items()]

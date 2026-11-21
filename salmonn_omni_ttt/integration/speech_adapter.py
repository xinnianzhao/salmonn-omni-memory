"""ABLATION: identify the existing upstream speech adapter, never its encoder."""

ADAPTER_PREFIXES = ("base_model.ln_speech.", "base_model.speech_enc_llm_proj.")


def is_speech_adapter_parameter(name):
    return name.startswith(ADAPTER_PREFIXES)


def speech_adapter_enabled(model):
    config = getattr(model, "experiment_config", None)
    return bool(config and config.training.train_speech_adapter)

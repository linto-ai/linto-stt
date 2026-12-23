import torch

from .backends import TRANSCRIPTION_REQUEST_MODEL_TYPES

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "auto": "auto",
}

# Model types served with the code of their repository (trust_remote_code), unknown
# to transformers: ibm-granite/granite-speech-4.1-2b-nar (non-autoregressive).
REMOTE_CODE_MODEL_TYPES = frozenset({"granite_speech_nar"})


def _raw_config(model_name):
    """A checkpoint's config.json as a dict, read without transformers (which cannot
    load the config of a model type it does not know without its remote code)."""
    import json
    import os

    path = os.path.join(model_name, "config.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_name, "config.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _raw_model_type(model_name):
    return _raw_config(model_name).get("model_type", "")


def load_asr_model(model_name, device, dtype="bfloat16", attn_implementation=None):
    """Load a transformers-native ASR processor + model, by checkpoint model type.

    - ``qwen3_asr`` (e.g. Qwen/Qwen3-ASR-1.7B-hf): an LLM-style model loaded via
      Qwen3ASRForConditionalGeneration (apply_transcription_request protocol).
    - ``cohere_asr_v2`` (CohereLabs/cohere-transcribe-2.0, -nano): an
      encoder-decoder with ``apply_transcription_request``, loaded via
      AutoModelForSpeechSeq2Seq.
    - ``omniasr`` (hf-audio/omniasr-llm-*-v2): AutoModelForMultimodalLM.
    - other models whose processor has ``apply_transcription_request`` (Voxtral,
      Canary, GLM-ASR...): refused (ValueError), as their prompts and outputs differ.
    - any other type (e.g. ``cohere_asr``): a Whisper-like speech-to-text
      encoder-decoder, loaded via AutoModelForSpeechSeq2Seq (built-in support,
      no remote code).

    The backend (see backends.py) picks the protocol from the model type and the
    processor.
    """
    from transformers import AutoConfig, AutoProcessor

    torch_dtype = _DTYPES.get(dtype, torch.bfloat16)
    device_map = "auto" if "cuda" in str(device) else str(device)
    model_type = _raw_model_type(model_name)
    if model_type in REMOTE_CODE_MODEL_TYPES:
        return _load_remote_code_model(model_name, torch_dtype, device_map, attn_implementation)

    config = AutoConfig.from_pretrained(model_name)
    model_type = getattr(config, "model_type", "")

    processor = AutoProcessor.from_pretrained(model_name)

    if model_type == "qwen3_asr":
        # Qwen3ASRForConditionalGeneration is the concrete class; fall back to the
        # generic multimodal Auto mapping if this transformers only exposes that.
        try:
            from transformers import Qwen3ASRForConditionalGeneration as _ModelCls
        except ImportError:
            from transformers import AutoModelForMultimodalLM as _ModelCls
        kwargs = {"torch_dtype": torch_dtype, "device_map": device_map}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        model = _ModelCls.from_pretrained(model_name, **kwargs).eval()
    elif hasattr(processor, "apply_transcription_request") and model_type != "cohere_asr_v2":
        if model_type not in TRANSCRIPTION_REQUEST_MODEL_TYPES:
            raise ValueError(
                f"{model_name} (model type {model_type!r}) is not supported on the "
                "transformers backend. Supported there: Qwen3-ASR, Omnilingual ASR, Cohere "
                "Transcribe (03-2026 and 2), Whisper and the non-autoregressive Granite "
                "Speech; other models run on the vllm backend (see the engine README)."
            )
        from transformers import AutoModelForMultimodalLM

        kwargs = {"dtype": torch_dtype, "device_map": device_map}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        model = AutoModelForMultimodalLM.from_pretrained(model_name, **kwargs).eval()
    else:
        from transformers import AutoModelForSpeechSeq2Seq

        kwargs = {"dtype": torch_dtype, "device_map": device_map}
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name, **kwargs).eval()
    return processor, model


def _load_remote_code_model(model_name, torch_dtype, device_map, attn_implementation=None):
    """A model of REMOTE_CODE_MODEL_TYPES: granite_speech_nar, with its own
    transcribe() method. Its card asks for flash_attention_2, which keeps the
    recordings of a packed batch apart; the engine sends one segment at a time, so
    SDPA gives the same result when flash-attn is not installed."""
    import importlib.util

    from transformers import AutoModel, AutoProcessor

    if not attn_implementation:
        attn_implementation = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name, trust_remote_code=True, dtype=torch_dtype, device_map=device_map,
        attn_implementation=attn_implementation,
    ).eval()
    return processor, model


def load_asr_backend(backend, model_name, device, dtype="bfloat16", attn_implementation=None):
    """Build the ASR backend selected by `BACKEND`.

    - ``transformers``: in-process Hugging Face transformers (Qwen3-ASR + Cohere).
    - ``vllm``: a managed ``vllm serve`` subprocess, over HTTP (Qwen3-ASR + Cohere).
    - ``vllm_offline``: in-process ``vllm.LLM`` (Qwen3-ASR only), for benchmarking
      against the ``vllm`` serve backend.

    Returns an object exposing ``transcribe(audio, language, prompt) ->
    (text, detected_language)``. The forced aligner (word timestamps) is loaded
    separately and is the same regardless of backend.
    """
    from .backends import TransformersASRBackend, VllmASRBackend, VllmServeBackend

    if backend == "transformers":
        processor, model = load_asr_model(model_name, device, dtype, attn_implementation)
        return TransformersASRBackend(processor, model)
    if backend == "vllm":
        return VllmServeBackend(model_name, device, dtype=dtype)
    if backend == "vllm_offline":
        return VllmASRBackend(model_name, device, dtype=dtype)
    raise ValueError(
        f"Unknown BACKEND={backend!r} "
        "(expected 'transformers', 'vllm' or 'vllm_offline')"
    )



import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import torch
import nemo.collections.asr as nemo_asr
from nemo.collections.asr.parts.utils.asr_confidence_utils import (
    ConfidenceConfig,
    ConfidenceConstants,
    ConfidenceMethodConfig,
    ConfidenceMethodConstants,
)
from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecodingConfig

from linto_stt.engines.nemo.stt import logger, ATT_CONTEXT_SIZE, ATT_CONTEXT_SIZE_RIGHT
from .utils import supports_cache_aware_streaming, enable_strip_lang_tags
import logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("nemo_logger").setLevel(logging.ERROR)


_UNEXPECTED_KEYS = re.compile(r'Unexpected key\(s\) in state_dict: ((?:"[^"]+"(?:, )?)+)')

# Weights of optional modules that a checkpoint may hold next to the model's: left out of the
# state dict (the "clean mode" of FluidVoice-Labs/fluid-speech-pro, an optional transcription
# style whose weights are added to the model's only when it is switched on).
OPTIONAL_WEIGHTS = ("clean_mode.",)


def only_unexpected_weights(message):
    """Names of the unexpected weights of a state_dict loading error (torch's
    load_state_dict message), when they are its only problem; [] otherwise (missing
    weights, size mismatch, or another error)."""
    if "Missing key(s) in state_dict" in message or "size mismatch" in message:
        return []
    found = _UNEXPECTED_KEYS.search(message)
    return re.findall(r'"([^"]+)"', found.group(1)) if found else []


class FrameCleaner(torch.nn.Module):
    """Residual block on the subsampled frames (LayerNorm, projection, depthwise time
    convolution, GELU, projection), that FluidVoice-Labs/fluid-speech-pro (a fine-tune of
    nvidia/parakeet-tdt-0.6b-v3) adds between the subsampling and the first Conformer layer.
    Adapted from fluid_speech.py of that repository (CC BY 4.0)."""

    def __init__(self, width, dim, kernel):
        super().__init__()
        self.ln = torch.nn.LayerNorm(width)
        self.down = torch.nn.Linear(width, dim)
        self.mix = torch.nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.up = torch.nn.Linear(dim, width)

    def forward(self, x):  # x: [batch, time, width]
        h = self.down(self.ln(x)).transpose(1, 2)
        return x + self.up(torch.nn.functional.gelu(self.mix(h)).transpose(1, 2))


def _attach_frame_cleaner(model, dim, kernel):
    encoder = model.encoder
    encoder.fv_insert = FrameCleaner(encoder.d_model, dim, kernel).to(next(encoder.parameters()).device)

    def clean_frames(module, args, out):
        if isinstance(out, tuple):
            return (encoder.fv_insert(out[0]),) + tuple(out[1:])
        return encoder.fv_insert(out)

    encoder.pre_encode.register_forward_hook(clean_frames)


def _state_dict_of(nemo_path):
    with tarfile.open(nemo_path) as tar, tempfile.TemporaryDirectory() as tmp:
        member = next(m for m in tar.getmembers() if os.path.basename(m.name) == "model_weights.ckpt")
        tar.extract(member, tmp)
        return torch.load(os.path.join(tmp, member.name), map_location="cpu", weights_only=True)


def _restore(model_type_or_file, device, strict):
    if model_type_or_file.endswith(".nemo"):
        return nemo_asr.models.ASRModel.restore_from(model_type_or_file, map_location=device, strict=strict)
    return nemo_asr.models.ASRModel.from_pretrained(model_type_or_file, map_location=device, strict=strict)


def _load_with_extra_modules(model_type_or_file, device):
    """A checkpoint with weights that the NeMo model class does not have: the blocks it is
    known to add (FluidVoice's FrameCleaner, declared in the `fluid_speech` section of its
    config) are added to the model, the optional modules (OPTIONAL_WEIGHTS) are left out,
    and every other weight is loaded strictly (an unknown one is an error)."""
    path = model_type_or_file
    if not path.endswith(".nemo"):
        path = nemo_asr.models.ASRModel.from_pretrained(model_type_or_file, return_model_file=True)
    model = nemo_asr.models.ASRModel.restore_from(path, map_location=device, strict=False)
    spec = model.cfg.get("fluid_speech")
    if spec is not None:
        _attach_frame_cleaner(model, int(spec.insert_dim), int(spec.insert_kernel))
        logger.info(f"Added the frame cleaner block of {model_type_or_file} (FluidVoice).")
    state = _state_dict_of(path)
    optional = [name for name in state if name.startswith(OPTIONAL_WEIGHTS)]
    for name in optional:
        del state[name]
    if optional:
        logger.info(f"{len(optional)} weights of optional modules ({', '.join(OPTIONAL_WEIGHTS)}) are not used.")
    model.load_state_dict(state, strict=True)
    return model


def load_nemo_model(model_type_or_file, device="cpu", download_root=None, decoding_strategy_if_hybrid=None):
    """Load a NeMo ASR model. `decoding_strategy_if_hybrid`: "ctc" to decode a
    hybrid RNN-T/CTC model with its CTC decoder; otherwise (None, "rnnt") the
    model keeps its own decoder, RNN-T for hybrid models."""
    start = time.time()
    logger.info(f"Loading Nemo model {model_type_or_file}...")
    default_cache_root = os.path.join(os.path.expanduser("~"), ".cache")
    if download_root is None:
        download_root = default_cache_root
    try:
        model = _restore(model_type_or_file, device, strict=True)
    except Exception as err:
        # Weights that the model class does not have (and no other problem): a checkpoint
        # with extra blocks, e.g. FluidVoice-Labs/fluid-speech-pro
        if not only_unexpected_weights(str(err)):
            raise
        model = _load_with_extra_modules(model_type_or_file, device)
    logger.info(f"Nemo model loaded. (t={time.time() - start:.2f}s)")
    if isinstance(model, nemo_asr.models.EncDecRNNTModel):
        if isinstance(model, nemo_asr.models.EncDecHybridRNNTCTCModel):
            if decoding_strategy_if_hybrid == "ctc":
                logger.info(
                    "You are using an hybrid model, changing decoding strategy to ctc")
                model.change_decoding_strategy(decoder_type="ctc")
            else:
                logger.info(
                    "You are using an hybrid model, using rnnt decoder")
    elif isinstance(model, nemo_asr.models.EncDecMultiTaskModel):
        decode_cfg = model.cfg.decoding
        decode_cfg.beam.beam_size = 1
        model.change_decoding_strategy(decode_cfg)

    _configure_attention_context(model)

    # Prompt-conditioned models emit inline language tags ("<fr-FR>"); enable the
    # model's native stripping (no-op for models that don't support it). Covers
    # the offline path; the streaming path re-applies it after it rebuilds the
    # decoding (see _configure_streaming_decoding).
    if enable_strip_lang_tags(model):
        logger.info("Enabled native language-tag stripping (strip_lang_tags).")

    return model


def _configure_attention_context(model):
    """Set the encoder's attention context [left, right] (encoder frames, ~80ms
    each), with model-dependent defaults.

    - Cache-aware streaming models: keep their TRAINED attention and only adjust
      the look-ahead via ``encoder.set_default_att_context_size``. Using
      ``rel_pos_local_attn`` here would REPLACE the trained attention and corrupt
      the streaming cache (it is meant to convert *offline* models). Default left
      is the model's own (ATT_CONTEXT_SIZE unset => unchanged); default right is 0
      (lowest latency, but worst boundary accuracy — raise it, e.g. to 13, for
      better start/end recognition).
    - Other (offline) models: bound the context by switching to local attention
      (``rel_pos_local_attn``). Default left 128; default right same as left.
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return

    if supports_cache_aware_streaming(model):
        if ATT_CONTEXT_SIZE is None and ATT_CONTEXT_SIZE_RIGHT is None:
            # Neither set: keep the model's TRAINED attention/look-ahead. Forcing a
            # value here (especially right=0) badly degrades quality, so we only
            # touch it when the user explicitly asks.
            logger.info(
                "Cache-aware streaming model: keeping trained att_context_size "
                f"({list(encoder.att_context_size)}).")
            return
        if not hasattr(encoder, "set_default_att_context_size"):
            logger.warning(
                "Cache-aware streaming model exposes no set_default_att_context_size; "
                "cannot set the look-ahead context.")
            return
        current = encoder.att_context_size
        default_left = current[0] if isinstance(current[0], int) else current[0][0]
        left = ATT_CONTEXT_SIZE if ATT_CONTEXT_SIZE is not None else default_left
        right = ATT_CONTEXT_SIZE_RIGHT if ATT_CONTEXT_SIZE_RIGHT is not None else 0
        logger.info(
            f"Cache-aware streaming model: setting att_context_size=[{left}, {right}]")
        encoder.set_default_att_context_size(att_context_size=[left, right])
    else:
        left = ATT_CONTEXT_SIZE if ATT_CONTEXT_SIZE is not None else 128
        right = ATT_CONTEXT_SIZE_RIGHT if ATT_CONTEXT_SIZE_RIGHT is not None else left
        if left <= 0 or not hasattr(model, "change_attention_model"):
            return
        logger.info(
            f"Offline model: switching to local attention "
            f"(att_context_size=[{left}, {right}]).")
        model.change_attention_model(
            self_attention_model="rel_pos_local_attn",
            att_context_size=[left, right],
        )

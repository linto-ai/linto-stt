import logging
import os

import torch

logging.basicConfig(
    format="[%(asctime)s,%(msecs)03d %(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("__stt__")

# Order GPUs as nvidia-smi shows them (set before any CUDA init).
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# --- Qwen3-ASR decoding knobs (documented in ENV.md and the engine README) ---

# Inference backend (see backends.py). One of:
#   "vllm"          (default) a managed `vllm serve` subprocess, over HTTP
#                   (Qwen3-ASR + Cohere); higher throughput, GPU + `hf-vllm` extra.
#   "transformers"  in-process Hugging Face transformers (Qwen3-ASR + Cohere);
#                   the portable fallback (CPU-capable, `hf` extra).
#   "vllm_offline"  in-process `vllm.LLM` (Qwen3-ASR only); undocumented on
#                   purpose (slower than "vllm" beyond 20 s of audio, fewer
#                   models), kept only to benchmark against the "vllm" serve
#                   backend: see the `VllmASRBackend` docstring in backends.py.
# A seam so the backend is swappable without touching the engine contract.
BACKEND = os.environ.get("BACKEND", "vllm").lower()

# Compute dtype of the model weights.
DTYPE = os.environ.get("DTYPE", "bfloat16")

# Cap on generated tokens per pass (per chunk for long audio). It is only a
# safety cap: generation stops at the end-of-speech token, so a generous value
# costs nothing for short audio but avoids truncating a dense chunk. ~1280 covers
# a dense 4-minute chunk (the default chunk length below).
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1280"))

# Long-audio handling. VRAM grows ~linearly with audio length and MAX_NEW_TOKENS
# caps the transcript, so audio longer than LONG_FILE_THRESHOLD seconds is
# transcribed in consecutive (non-overlapping) chunks of LONG_FILE_CHUNK_LEN
# seconds and the per-chunk results concatenated (word timestamps offset by each
# chunk's start time). The 4-minute default keeps the per-pass footprint modest
# (~8 GB for the 1.7B model, both models loaded) and stays under the forced
# aligner's documented ~5-minute limit. Raise all three (threshold, chunk len,
# MAX_NEW_TOKENS) together for fewer/larger passes on a GPU with spare VRAM.
LONG_FILE_THRESHOLD = int(os.environ.get("LONG_FILE_THRESHOLD", "240"))
LONG_FILE_CHUNK_LEN = int(os.environ.get("LONG_FILE_CHUNK_LEN", "240"))
# Whether they were set: when not, a model may have its own default (Granite
# Speech on the vLLM backend: chunks of 120 s; Omnilingual ASR and Phi-4-multimodal:
# 40 s; as their documentation advises).
LONG_FILE_SETTINGS_FROM_ENV = bool(
    os.environ.get("LONG_FILE_THRESHOLD") or os.environ.get("LONG_FILE_CHUNK_LEN")
)

# Attention kernel, e.g. "flash_attention_2" (needs flash-attn + fp16/bf16).
# None lets transformers pick its default ("sdpa").
ATTN_IMPLEMENTATION = os.environ.get("ATTN_IMPLEMENTATION") or None

# Transcript style, for the models that have one (Cohere Transcribe 2):
# "verbatim" keeps the disfluencies (fillers such as "euh", repetitions), "clean"
# removes them.
# Word timestamps of the models that produce them (Cohere Transcribe 2), instead of the
# forced aligner (ALIGNER_MODEL), which stays the fallback. "false": always the aligner.
NATIVE_WORD_TIMESTAMPS = os.environ.get("NATIVE_WORD_TIMESTAMPS", "true").strip().lower() in (
    "1", "true", "yes", "on"
)

TRANSCRIPT_MODE = (os.environ.get("TRANSCRIPT_MODE") or "verbatim").strip().lower()
if TRANSCRIPT_MODE not in ("verbatim", "clean"):
    raise ValueError(f"Invalid TRANSCRIPT_MODE={TRANSCRIPT_MODE!r}: use 'verbatim' or 'clean'")

# Default hotwords/keywords used to bias decoding (proper nouns, jargon). They
# are passed to the model as its context `prompt`. A falsy value means no
# biasing. Overridable per request via the `hotwords` query parameter / task
# argument (mirrors LANGUAGE/language).
HOTWORDS = os.environ.get("HOTWORDS") or None

# Language identification (SpeechBrain ECAPA, VoxLingua107; see
# processing/languages.py). When on (the default), it is loaded at startup and,
# for a request without a language (LANGUAGE / language = "*"), identifies the
# language among those the ASR model supports, before the transcription: the
# language is passed to the model, used for the aligner choice and returned.
# Off: the model detects the language itself when it can (Qwen3-ASR, Whisper,
# Voxtral), and the request is rejected when it cannot (Cohere).
LANGUAGE_IDENTIFICATION = os.environ.get("LANGUAGE_IDENTIFICATION", "true").strip().lower() in (
    "1", "true", "yes", "on"
)
# The language identification model: a Hugging Face ID, or a local folder with
# the same files (e.g. a copy of the repository, for a machine without internet).
LANGUAGE_IDENTIFICATION_MODEL = (
    os.environ.get("LANGUAGE_IDENTIFICATION_MODEL") or "speechbrain/lang-id-voxlingua107-ecapa"
)
# Seconds of audio, from the start, the identification is run on.
LANGUAGE_IDENTIFICATION_MAX_DURATION = 30
# The languages the identification chooses among: "documented" (the default),
# those of the model card when it lists them, else those the model supports;
# "supported", all those the model supports (Voxtral, Granite Speech: the 100 of
# vLLM, where the card documents 6 to 8; on a short French "Bonjour", the most
# likely of the 100 is Breton).
LANGUAGE_IDENTIFICATION_LANGUAGES = (
    os.environ.get("LANGUAGE_IDENTIFICATION_LANGUAGES") or "documented"
).strip().lower()
if LANGUAGE_IDENTIFICATION_LANGUAGES not in ("documented", "supported"):
    raise ValueError(
        f"Invalid LANGUAGE_IDENTIFICATION_LANGUAGES={LANGUAGE_IDENTIFICATION_LANGUAGES!r}: "
        "use 'documented' or 'supported'"
    )

# Companion forced aligner used to produce word-level timestamps: "mms" (Meta's
# language-agnostic MMS CTC aligner, the default), or a Qwen3-ForcedAligner
# checkpoint (see processing/aligners.py). The MMS aligner is the default because
# it makes far fewer gross errors on meetings (benchmark/README.md: words off by
# more than 0.5 s, and words left without duration), for any language and length.
# It is only loaded and run when a request asks for metadata (word timestamps);
# plain-text requests never touch it, so it adds no cost to the fast path. Set
# ALIGNER_MODEL empty / "none" to disable alignment (the `words` list is then
# returned empty for metadata requests). ALIGNER_FALLBACK_MODEL names an optional
# second aligner (none by default), used for the requests the primary one does
# not cover (a language outside its set, audio over its duration limit): useful
# only behind the Qwen aligner.


def _optional_model(name):
    return None if name.strip().lower() in ("", "none", "false", "0") else name


ALIGNER_MODEL = _optional_model(os.environ.get("ALIGNER_MODEL", "mms"))
ALIGNER_FALLBACK_MODEL = _optional_model(os.environ.get("ALIGNER_FALLBACK_MODEL", "none"))


def set_num_threads(n):
    torch.set_num_threads(n)


NUM_THREADS = os.environ.get("NUM_THREADS") or os.environ.get("OMP_NUM_THREADS") or None
if NUM_THREADS is None:
    NUM_THREADS = torch.get_num_threads()
NUM_THREADS = int(NUM_THREADS)

set_num_threads(1)

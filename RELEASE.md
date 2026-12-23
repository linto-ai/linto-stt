# 2.2.1
- HF engine: new models
    - Phi-4-multimodal, on the vLLM backend only (chat endpoint, with the speech LoRA adapter of its repository)
    - Omnilingual ASR (Meta's `omniasr` LLM variants), on the transformers backend only
    - Non-autoregressive Granite Speech 4.1 2B (`granite-speech-4.1-2b-nar`, with the code of its repository), on the transformers backend only
    - Cohere Transcribe 2 (`cohere-transcribe-2.0` and `-nano`), on the transformers backend only; `TRANSCRIPT_MODE=clean` removes its disfluencies; its own word timestamps are used instead of the forced aligner (`NATIVE_WORD_TIMESTAMPS`)
- HF engine: word timestamps from the MMS forced aligner by default (`ALIGNER_MODEL=mms`), with no fallback aligner (`ALIGNER_FALLBACK_MODEL=none`), instead of the Qwen3-ForcedAligner with MMS as a fallback: on French meetings, the Qwen aligner put many more words far from where they are said (word starts off by more than 0.5 s: 13 to 22% of the words, against 6% for MMS) and left about a fifth of the words without duration. The Qwen aligner stays available (`ALIGNER_MODEL=Qwen/Qwen3-ForcedAligner-0.6B-hf`)
- HF engine: `VLLM_SERVER_URL`, to use a vLLM server started separately (`BACKEND=vllm`) instead of a `vllm serve` started by the engine; this also allows Cohere Transcribe 2 on vLLM, through a server that serves it, with the model's own word timestamps
- HF engine: transformers >= 5.27 (needed by Cohere Transcribe 2; Omnilingual ASR needs >= 5.24) for both the `hf` and `hf-vllm` extras, so also in the GPU Docker image
- Whisper engine: fix Hugging Face models of the large-v3 family given by their identifier (e.g. `openai/whisper-large-v3-turbo`, or the fine-tuned `TheStageAI/thewhisper-large-v3-turbo`), which failed at the first transcription ("expected an input with shape (1, 128, 3000)"): their `preprocessor_config.json` and `tokenizer.json` are now copied at the conversion to CTranslate2, and added to models converted before. Without pip (environments created by uv), the converter's dependencies are installed with uv; in the Docker image (engine run as a non-root user), the dependencies installed at runtime by pip in the user's site-packages could not be imported, which made every such conversion fail
- Whisper, NeMo and HF engines: fix a CPU deadlock that prevented warming up the model with `DEVICE=cpu` (Celery tasks hung when the model had been run before Celery forked its workers): the models are now loaded at startup, with one warmup transcription, on every device, so that requests do not wait for the model to load (except, in Celery mode on CPU, a task sent while the worker processes are still warming up: the main process reports ready before them, and the task waits in the queue)
- NeMo engine: support FluidVoice `fluid-speech-pro` (a Parakeet TDT 0.6B v3 fine-tune), whose checkpoint adds a block that NeMo's model class does not have (a frame cleaner after the subsampling): the engine adds it; the weights of its optional "clean mode" are not used

# 2.2.0
- Hotwords are now a **per-request** parameter (the `hotwords` HTTP query parameter / Celery task argument) in addition to the `HOTWORDS` environment default, mirroring the existing per-request `language` handling (previously Whisper-only and settable only via the environment)
- New **HF** engine (`STT_ENGINE=hf`, HTTP and Celery task modes): Hugging Face ASR models, served with vLLM (default) or in-process `transformers`, with word timestamps. Supported models: Qwen3-ASR, Cohere Transcribe, Whisper, and on the vLLM backend Voxtral and Granite Speech (3.3, 4.1 and 5.0, with the prompts of their model card: punctuation and capitalization, hotwords for 4.1 and 5.0, a given language for 5.0). Requests without a language get it identified first (SpeechBrain ECAPA, among the model's documented languages, else the ones it supports, see `LANGUAGE_IDENTIFICATION_LANGUAGES`; `LANGUAGE_IDENTIFICATION`, on by default; `LANGUAGE_IDENTIFICATION_MODEL` for a local copy). The engine runs without internet access, with pre-filled caches or local model folders (documented in its README). See the [engine README](linto_stt/engines/hf/README.md)
- Whisper engine: recover speech lost to hallucinated subtitle credits or video outros ("Sous-titrage Société Radio-Canada", "Merci d'avoir regardé cette vidéo"), which could replace up to 30 s of speech: such time ranges, and time ranges of speech without any word, are decoded again with shifted windows and without the hotwords (`HALLUCINATION_REDECODE`, on by default)
- NeMo engine: hotwords (`HOTWORDS`, per-request `hotwords`) with NeMo's GPU phrase boosting (offline transcription; CTC, RNN-T/TDT and Canary models), weighted by 2 for fewer than 100 hotwords and 1 for more, or by `HOTWORDS_BOOSTING_ALPHA` when set
- NeMo and Whisper engines: the model-load lock file is created in the temp directory instead of the working directory
- Kaldi engine: fix LinTO models (`MODEL_TYPE=lin`, acoustic model and decoding graph), which were no longer converted to the Vosk format since 2.0.0; the conversion now runs in the engine (Docker and local runs), `MODEL_TYPE` is detected when unset, and new `AM_PATH` / `LM_PATH` variables locate the models. Also fix the word list and confidence score of Kaldi transcriptions (always empty / 0)
- Docker images (all engines):
    - Security: bump vulnerable Python dependencies (notably python-multipart, which fixes an arbitrary file write through the HTTP upload endpoint, plus Pillow, urllib3, anyio, certifi, msgpack, fsspec)
    - Smaller attack surface: no `uv`, no `pip` (kept for Whisper, which may install a model converter at runtime) and no setuid/setgid binaries in the runtime images; the HF GPU image keeps only the C compiler and C headers that vLLM's Triton kernels need
    - No `ffmpeg`, system `libsndfile` or `netcat` in the runtime images. Celery tasks read audio files with libsndfile (WAV, FLAC, OGG, MP3); other formats (M4A/AAC, WebM...) must be converted to WAV upstream. This changes NeMo, which previously accepted any format through ffmpeg
    - Fix Celery tasks of the `whisper-torch` variant, whose image lacked the `ffmpeg` command its file loading required

# 2.1.1
- NeMo engine updates:
    - Add asymmetric local attention support. Configurable attention context via `ATT_CONTEXT_SIZE` (left) and the new `ATT_CONTEXT_SIZE_RIGHT` (right/look-ahead), with model-dependent defaults
    - Update NeMo toolkit to 3.x (pinned to a frozen `main` commit), required by newer models
    - Native cache-aware streaming for models that support it (e.g. `nvidia/nemotron-3.5-asr-streaming-0.6b`), automatically discriminated from offline models (which keep the buffered/simulated streaming path)
    - Support prompt-conditioned models (automatic language prompt, e.g. Nemotron ASR)
    - More robust model loading (OS-level `filelock` instead of the deprecated `lockfile`)
- Whisper engine updates:
    - Fix VAD option (silero was run when VAD was enabled, even if auditok -the default- was specified)
    - When VAD is enabled and finds no speech at all in an audio (silence, noise, music), decode nothing instead of the whole audio (which made Whisper hallucinate subtitle credits on silent chunks)
    - Use of LinTO faster-whisper fork, to support more whisper models (French finetuned & distilled model)

# 2.1.0
- NeMo engine updates:
    - Fix memory leak
    - Fix timestamps when VAD is enabled
    - Add support for specified (source and target) language
    - Add local attention support
- Whisper engine updates:
    - Fix issue #128 (speech dropped with empty or very short initial prompt)
    - Implement hotwords feature (environment variable HOTWORDS)

# 2.0.0
- Project restructuring: all engines (whisper, nemo, kaldi, kyutai) unified under a single `linto_stt` Python package
- Migration to [UV](https://docs.astral.sh/uv/) for dependency management, replacing `requirements.txt` with `pyproject.toml` and `uv.lock`
- Single Dockerfile for all engines (build arg `STT_ENGINE`)
- Unified entry point: `uv run main.py -m [http|websocket|task] -e [engine]`
- Python 3.12+ required
- Comprehensive test suite with `pytest` instead of `unittest`

## Previous releases (1.x)

Prior to 2.0.0, each DockerFile (now engine) had its own independent versioning:

- [Whisper releases](linto_stt/engines/whisper/RELEASE.md) (up to 1.0.7)
- [NeMo releases](linto_stt/engines/nemo/RELEASE.md) (up to 1.0.2)
- [Kaldi releases](linto_stt/engines/kaldi/RELEASE.md) (up to 1.1.0)
- [Kyutai releases](linto_stt/engines/kyutai/RELEASE.md) (up to 0.1.0)

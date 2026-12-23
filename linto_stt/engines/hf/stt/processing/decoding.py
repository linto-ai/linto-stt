import time

import torch

from linto_stt.hotwords import parse_hotwords
from linto_stt.engines.hf.stt import (
    HOTWORDS,
    LONG_FILE_CHUNK_LEN,
    LONG_FILE_SETTINGS_FROM_ENV,
    LONG_FILE_THRESHOLD,
    NATIVE_WORD_TIMESTAMPS,
    logger,
)

from .languages import describe, identify_language
from .utils import SAMPLE_RATE, get_language, normalize_language_code


def _hotwords_prompt(hotwords, asr=None):
    """Turn a hotwords string into the model's prompt: the backend's own format
    when it has one (Granite Speech: ``"Keywords: a, b, c"``), else Qwen3-ASR's
    documented context prompt, ``"Vocabulary: a, b, c."`` (see the Qwen3-ASR
    model card). The terms follow the common hotwords format
    (linto_stt/hotwords.py). Returns None when there are no hotwords (so no
    prompt is sent).
    """
    terms = parse_hotwords(hotwords)
    if not terms:
        return None
    to_prompt = getattr(asr, "hotwords_prompt", None)
    if to_prompt is not None:
        return to_prompt(terms)
    return "Vocabulary: " + ", ".join(terms) + "."


def _long_file_settings(asr):
    """(threshold, chunk length) in seconds for the audio the engine cuts: the
    LONG_FILE_* settings when set, else the backend's own chunk length when it
    has one (Granite Speech on the vLLM backend: 120 s; Omnilingual ASR and
    Phi-4-multimodal: 40 s), else the defaults."""
    own = getattr(asr, "long_file_chunk_len", None)
    if LONG_FILE_SETTINGS_FROM_ENV or not own:
        return LONG_FILE_THRESHOLD, LONG_FILE_CHUNK_LEN
    return own, own


def decode(audio, model, with_word_timestamps, language=None, hotwords=None):
    """Transcribe a mono 16 kHz float32 numpy array with the loaded ASR model.

    - `language`: a code ("fr") or name ("French") forces the language; it must
      be one the model supports (else ValueError, an HTTP 400). None / "*": with
      LANGUAGE_IDENTIFICATION, the language is identified first (among the
      model's languages) and forced; without, the model detects it itself (and
      may transcribe multilingually), or the request is rejected if it cannot.
    - `hotwords`: free-text words/phrases to bias the transcription toward
      (proper nouns, jargon). Passed to the model as its context `prompt`.
      `None` falls back to the `HOTWORDS` env default; a falsy value disables
      biasing.
    - `with_word_timestamps`: when True, run the companion forced-alignment model
      to produce word-level timestamps (``words`` = list of {word, start, end, conf}).
      When False, no alignment runs and ``words`` is the plain token list.

    Returns the standard STT dict: {text, language, confidence-score, words}.
    """
    language = get_language(language)
    if hotwords is None:
        hotwords = HOTWORDS

    # Validate the request against what this model can do (capabilities detected
    # from the processor, not the model name), with clear client errors.
    asr = model.asr
    if hotwords and not asr.supports_hotwords:
        raise ValueError(
            "This model does not support hotwords; unset HOTWORDS and the "
            "request `hotwords` parameter."
        )
    accepted = getattr(asr, "accepted_languages", None)
    recommended = getattr(asr, "recommended_languages", None)
    identified = False
    if language:
        # A given language is never second-guessed (no identification), but it
        # must be one the model supports.
        if accepted and language not in accepted:
            raise ValueError(
                f"Language {language!r} is not supported by this model "
                f"(supported: {describe(accepted)})."
            )
        if recommended and language not in recommended:
            logger.warning(
                f"Language {language!r} is not among the model's documented languages "
                f"({describe(recommended)}): the transcription may be poor"
            )
    elif model.language_identifier is not None:
        language = identify_language(model.language_identifier, audio, accepted, recommended)
        identified = True
    if not language and not asr.supports_language_auto:
        raise ValueError(
            "This model has no automatic language detection; set LANGUAGE or the "
            "request `language` parameter (e.g. 'fr', 'en'), or enable "
            "LANGUAGE_IDENTIFICATION."
        )
    asr_language = language
    if language and not asr.supports_language_spec:
        if not identified:
            raise ValueError(
                "This model does not take a forced language; unset LANGUAGE (or set "
                "it to '*') and the request `language` parameter."
            )
        asr_language = None  # identified: returned, but not passed to the model
    elif identified and not getattr(asr, "forces_identified_language", True):
        # Granite Speech translates when the language is wrong; Omnilingual ASR
        # transcribes worse with a wrong one, and no better with the right one.
        asr_language = None
    prompt = _hotwords_prompt(hotwords, asr)

    duration = len(audio) / SAMPLE_RATE
    threshold, chunk_len = _long_file_settings(asr)
    # Some backends split long audio themselves (vLLM's transcription endpoint
    # chunks server-side ~30 s; Cohere Transcribe and Whisper cut it themselves), so
    # the engine must not also chunk them: LONG_FILE_THRESHOLD then has no effect.
    # It only applies to the models that do not (handles_long_audio False): Qwen3-ASR,
    # Omnilingual ASR and the NAR Granite Speech in-process; Voxtral, Granite Speech
    # and Phi-4-multimodal on the vLLM backend.
    if duration <= threshold or getattr(asr, "handles_long_audio", False):
        text, words, result_language = _transcribe_segment(
            model, audio, with_word_timestamps, asr_language, prompt, language
        )
    else:
        logger.info(
            f"Audio is {duration:.0f}s (> {threshold}s): transcribing in "
            f"{chunk_len}s chunks"
        )
        text, words, result_language = _transcribe_long(
            model, audio, with_word_timestamps, asr_language, prompt, chunk_len, language
        )
    if identified:
        result_language = language

    return {
        "text": text,
        # The given or identified language, else the one the model reports
        # (transformers backend), else "*" (unknown: the vLLM transcription
        # endpoint does not return the language it detected).
        "language": result_language or "*",
        # The models served here expose no usable confidence: a constant 1.0
        # keeps the output format of the other engines (a number in [0, 1]).
        "confidence-score": CONFIDENCE,
        "words": words,
    }


def _transcribe_segment(model, audio, with_word_timestamps, language, prompt,
                        aligner_language=None):
    """Transcribe a single audio segment (short enough for one model pass).

    Returns (text, words, result_language). `language` is an ISO code or None,
    `prompt` the already-built context prompt (or None). `aligner_language`: the
    language for the forced aligner when it is not given to the model (an
    identified language, see forces_identified_language). The ASR step runs on the
    selected backend (`model.asr`); word timestamps always use the transformers
    forced aligner below.
    """
    start_t = time.time()
    timed = None
    if with_word_timestamps and NATIVE_WORD_TIMESTAMPS and getattr(model.asr, "native_word_timestamps", False):
        # The model's own word timestamps (forced aligner as the fallback).
        text, detected, timed = model.asr.transcribe_with_words(audio, language=language, prompt=prompt)
        # No forced alignment follows to give the memory back (see _align_words): do
        # it here. Otherwise PyTorch keeps the memory of each request reserved, and
        # files of growing durations fragment it (Cohere Transcribe 2.0-nano: 8.4 GB
        # reserved after a 20-minute file, instead of 5.2 GB). Time cost not measurable.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        text, detected = model.asr.transcribe(audio, language=language, prompt=prompt)
    # Normalise to an ISO code: a detected language comes back as a full English
    # name ("French"), a forced one is already a code ("fr") -- unify them.
    result_language = normalize_language_code(detected or language)
    logger.info(f"Transcription complete (t={time.time() - start_t}s)")

    if not with_word_timestamps:
        words = text.split()
    elif timed is not None:
        words = words_from_timed_words(text, timed)
    elif text and model.has_aligner:
        words = _align_words(model, audio, text, result_language or language or aligner_language)
    else:
        # Metadata requested but alignment is disabled or there is no text.
        words = []

    return text, words, result_language


def _transcribe_long(model, audio, with_word_timestamps, language, prompt,
                     chunk_len=LONG_FILE_CHUNK_LEN, aligner_language=None):
    """Transcribe long audio in consecutive non-overlapping chunks and merge.

    Chunks are cut at fixed boundaries (no overlap), so the concatenated words
    still reconstruct the concatenated text. Word timestamps from each chunk are
    offset by that chunk's start time. A word spoken exactly across a cut may be
    split at the boundary; keep chunks a few minutes long to make this rare.
    """
    chunk_samples = chunk_len * SAMPLE_RATE
    texts = []
    words = []
    languages = []
    for start in range(0, len(audio), chunk_samples):
        segment = audio[start : start + chunk_samples]
        seg_text, seg_words, seg_language = _transcribe_segment(
            model, segment, with_word_timestamps, language, prompt, aligner_language
        )
        if seg_text:
            texts.append(seg_text)
        if seg_language:
            languages.append(seg_language)
        if with_word_timestamps:
            offset = start / SAMPLE_RATE
            for w in seg_words:
                w["start"] += offset
                w["end"] += offset
            words.extend(seg_words)

    text = " ".join(texts)
    if not with_word_timestamps:
        words = text.split()
    # Use the first chunk's detected language (forced language is identical
    # across chunks; auto-detect is normally consistent for one recording).
    result_language = languages[0] if languages else normalize_language_code(language)
    return text, words, result_language


CONFIDENCE = 1.0  # constant confidence (transcript and words), see decode()


def words_from_timed_words(text, timed):
    """The words of `text` (one per whitespace token, as the forced aligner gives
    them) with the times of `timed`, the (word, start, end) a model gave for the
    words it could time, in order. A token it did not time (a stand-alone "?", or a
    word it could not align) gets the end of the previous word (zero duration), or
    the start of the next one at the beginning: the times stay continuous."""
    import difflib

    tokens = text.split()
    times = [None] * len(tokens)
    matcher = difflib.SequenceMatcher(a=tokens, b=[w for w, _, _ in timed], autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            _, start, end = timed[block.b + k]
            times[block.a + k] = (float(start), float(end))
    words = []
    for i, token in enumerate(tokens):
        if times[i] is None:
            previous = next((times[j][1] for j in range(i - 1, -1, -1) if times[j]), None)
            if previous is None:
                previous = next((times[j][0] for j in range(i + 1, len(tokens)) if times[j]), 0.0)
            times[i] = (previous, previous)
        start, end = times[i]
        words.append({"word": token, "start": start, "end": end, "conf": CONFIDENCE})
    return words


def _align_words(model, audio, text, language):
    """Word-level timestamps for `text` from the forced aligner that covers the
    request (language and audio duration; primary or fallback, see aligners.py).
    Returns a list of {word, start, end} dicts (times in seconds), one per
    whitespace token."""
    aligner = model.aligner_for(language, duration=len(audio) / SAMPLE_RATE)
    start_t = time.time()
    words = aligner.align(audio, text, language)
    for w in words:
        w["conf"] = CONFIDENCE
    logger.info(f"Forced alignment complete with {aligner.name} (t={time.time() - start_t}s)")
    # Give the alignment's working memory back to the GPU: PyTorch would otherwise
    # keep it reserved (several GB after a long file), next to the vLLM server and
    # any other worker sharing the card.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return words

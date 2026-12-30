"""Voice in / voice out for AbrarAI — free only.

STT: Groq Whisper (whisper-large-v3-turbo) using the existing
     GROQ_API_KEY secret — no new key, no card.
TTS: gTTS (free, no key). Works on Streamlit Cloud.

Both fail gracefully: callers get None / an exception message and the
text chat keeps working.
"""

from __future__ import annotations

import io
import os
import re

STT_MODEL = "whisper-large-v3-turbo"
MAX_TTS_CHARS = 1200  # keep audio short; long answers are truncated


def transcribe(audio_bytes: bytes, filename: str = "voice.wav") -> str:
    """Transcribe recorded audio with Groq Whisper. Raises on failure."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    from groq import Groq

    client = Groq(api_key=api_key)
    result = client.audio.transcriptions.create(
        model=STT_MODEL,
        file=(filename, audio_bytes),
    )
    return (result.text or "").strip()


def _clean_for_speech(text: str) -> str:
    """Strip markdown/links so TTS reads clean prose."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)      # links -> label
    text = re.sub(r"https?://\S+", "", text)                   # bare URLs
    text = re.sub(r"[*_#>`|]", "", text)                       # md symbols
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)        # bullets
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_TTS_CHARS:
        cut = text[:MAX_TTS_CHARS]
        # end at the last full sentence if possible
        if ". " in cut:
            cut = cut.rsplit(". ", 1)[0] + "."
        text = cut
    return text


def synthesize(text: str, lang: str = "en") -> bytes:
    """Text -> MP3 bytes via gTTS. Raises on failure."""
    from gtts import gTTS

    spoken = _clean_for_speech(text)
    if not spoken:
        raise ValueError("Nothing to speak.")
    buf = io.BytesIO()
    gTTS(text=spoken, lang=lang).write_to_fp(buf)
    return buf.getvalue()

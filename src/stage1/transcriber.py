"""
Audio transcription using ElevenLabs Scribe v2.
"""
import subprocess
import httpx
from pathlib import Path
from loguru import logger
from src.utils.config import config


def extract_audio(video_path: Path) -> Path:
    audio_path = video_path.parent / f"{video_path.stem}_audio.mp3"
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-acodec", "libmp3lame", "-q:a", "4",
        str(audio_path), "-y", "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {result.stderr}")
    return audio_path


def transcribe_audio(video_path: Path) -> dict:
    audio_path = extract_audio(video_path)
    try:
        logger.info(f"Transcribing {video_path.name} with ElevenLabs Scribe v2...")
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        response = httpx.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": config.ELEVENLABS_KEY},
            files={"file": (audio_path.name, audio_bytes, "audio/mpeg")},
            data={"model_id": "scribe_v2", "tag_audio_events": "true", "diarize": "false"},
            timeout=120.0
        )

        if response.status_code == 200:
            data = response.json()
            transcript = data.get("text", "").strip()
            lang_code = data.get("language_code", "en")

            # Build language name from code (ElevenLabs lang_name can be unreliable)
            lang_name = _lang_code_to_name(lang_code)

            # Real speech = meaningful text (not just audio event tags like [outro jingle])
            clean = transcript.replace("[", "").replace("]", "").strip()
            has_real_speech = len(clean) > 10 and not _is_only_audio_events(transcript)

            logger.info(f"Transcribed [{lang_code}/{lang_name}] has_speech={has_real_speech}: {transcript[:100]}")
            return {
                "transcript": transcript,
                "language_code": lang_code,
                "language_name": lang_name,
                "has_speech": has_real_speech,
                "words": data.get("words", [])
            }
        elif response.status_code == 429:
            import time
            logger.warning("ElevenLabs rate limit — waiting 30s...")
            time.sleep(30)
            return transcribe_audio(video_path)
        else:
            logger.error(f"Scribe API error {response.status_code}: {response.text}")
            return _empty()
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return _empty()
    finally:
        if audio_path.exists():
            audio_path.unlink()


def _is_only_audio_events(text: str) -> bool:
    """True if transcript is only bracketed audio events like [music] [applause]."""
    import re
    clean = re.sub(r'\[.*?\]', '', text).strip()
    return len(clean) < 5


def _lang_code_to_name(code: str) -> str:
    mapping = {
        "en": "English", "es": "Spanish", "fr": "French", "de": "German",
        "it": "Italian", "pt": "Portuguese", "por": "Portuguese",
        "zh": "Chinese", "ja": "Japanese", "ko": "Korean",
        "ar": "Arabic", "hi": "Hindi", "ru": "Russian",
        "nl": "Dutch", "pl": "Polish", "tr": "Turkish",
        "vi": "Vietnamese", "th": "Thai", "id": "Indonesian",
    }
    return mapping.get(code, code.upper())


def _empty() -> dict:
    return {"transcript": "", "language_code": "unknown", "language_name": "Unknown",
            "has_speech": False, "words": []}

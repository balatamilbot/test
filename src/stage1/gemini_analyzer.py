"""
Gemini 2.5 Pro — Translation + Video Descriptor generation.
"""
import json
import base64
from pathlib import Path
from loguru import logger
from google.genai import types
from src.utils.gemini_client import get_client, strip_json
from src.utils.config import config


def translate_to_english(transcript: str, language_code: str, language_name: str) -> dict:
    if language_code.startswith("en") or not transcript.strip():
        return {
            "translated_transcript": transcript,
            "translation_notes": "Already English or empty",
            "tone_analysis": {
                "sentiment": "unknown", "aggression_level": "unknown",
                "bullying_detected": False, "offensive_language": False,
                "humor_present": False, "notable_behaviors": []
            }
        }

    logger.info(f"Translating from {language_name} to English...")
    client = get_client()
    prompt = f"""Translate the following transcript from {language_name} to English.

IMPORTANT: Preserve tone exactly — aggression, sarcasm, bullying, offensive content, humor. Do NOT sanitize.

Transcript ({language_name}):
{transcript}

Return ONLY valid JSON:
{{
  "translated_transcript": "<full English translation>",
  "translation_notes": "<tone markers and nuances>",
  "tone_analysis": {{
    "sentiment": "positive|negative|neutral|mixed",
    "aggression_level": "none|mild|moderate|high",
    "bullying_detected": false,
    "offensive_language": false,
    "humor_present": false,
    "notable_behaviors": []
  }}
}}"""

    text = client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt).text
    return json.loads(strip_json(text))


def generate_video_descriptor(frames: list[Path], transcript_data: dict, translated_data: dict) -> dict:
    logger.info(f"Generating video descriptor ({len(frames)} frames)...")
    client = get_client()

    # Build multimodal content parts
    parts = []
    for frame_path in frames:
        with open(frame_path, "rb") as f:
            img_bytes = f.read()
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    transcript = translated_data.get("translated_transcript") or transcript_data.get("transcript", "")
    tone = translated_data.get("tone_analysis", {})

    text_prompt = f"""You are a precise video content analyst. Analyze these {len(frames)} frames from a 20-second video.

TRANSCRIPT (English): {transcript if transcript else "[No speech]"}
ORIGINAL LANGUAGE: {transcript_data.get('language_name', 'English')} ({transcript_data.get('language_code', 'en')})
HAS SPEECH: {transcript_data.get('has_speech', False)}
PRE-ANALYZED TONE: {json.dumps(tone)}

Return ONLY valid JSON:
{{
  "visual_elements": [],
  "has_host": false,
  "host_count": 0,
  "host_activity": null,
  "scene_type": "indoor|outdoor|screen_capture|mixed|animated",
  "environment": "specific environment",
  "audio_type": "speech|music|silent|mixed",
  "music_present": false,
  "interaction_level": "high|medium|low|none",
  "content_signals": [],
  "behavioral_signals": [],
  "exclusion_signals": [],
  "transcript_summary": "1-2 sentence summary",
  "inferred_intent": "creator intent",
  "content_category_hints": [],
  "safety_signals": {{
    "bullying_detected": false,
    "offensive_language": false,
    "aggression_level": "none|mild|moderate|high",
    "violence_present": false,
    "adult_content": false,
    "hate_speech": false,
    "harassment_detected": false
  }},
  "technical_features": {{
    "code_visible": false,
    "programming_language": null,
    "text_on_screen": [],
    "ui_elements": []
  }},
  "confidence_in_analysis": 0.9
}}"""

    parts.append(types.Part.from_text(text=text_prompt))

    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=[types.Content(role="user", parts=parts)]
    )
    descriptor = json.loads(strip_json(response.text))
    logger.info(f"Descriptor: scene={descriptor.get('scene_type')}, "
                f"host={descriptor.get('has_host')}, intent={descriptor.get('inferred_intent')}")
    return descriptor

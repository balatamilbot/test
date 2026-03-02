"""
Shared Gemini client using the new google.genai SDK.
All stages import from here.
"""
import time
from loguru import logger
from google import genai
from google.genai import types
from src.utils.config import config

_client = None

def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=config.GEMINI_KEY)
    return _client


def generate(model: str, contents, max_retries: int = 4, system: str = None) -> str:
    """
    Call Gemini with automatic retry on rate limits.
    Returns raw text response.
    """
    client = get_client()
    cfg = types.GenerateContentConfig(system_instruction=system) if system else None

    for attempt in range(max_retries):
        try:
            kwargs = {"model": model, "contents": contents}
            if cfg:
                kwargs["config"] = cfg
            response = client.models.generate_content(**kwargs)
            return response.text
        except Exception as e:
            err = str(e)
            if "429" in err or "quota" in err.lower() or "rate" in err.lower():
                wait = 60 * (attempt + 1)
                logger.warning(f"Gemini rate limit (attempt {attempt+1}) — waiting {wait}s...")
                time.sleep(wait)
            elif "503" in err or "overloaded" in err.lower():
                wait = 30 * (attempt + 1)
                logger.warning(f"Gemini overloaded — waiting {wait}s...")
                time.sleep(wait)
            else:
                logger.error(f"Gemini error: {e}")
                if attempt == max_retries - 1:
                    raise
    raise RuntimeError("Gemini max retries exceeded")


def strip_json(text: str) -> str:
    """Strip markdown code fences from LLM JSON response."""
    text = text.strip()
    if "```" in text:
        for part in text.split("```"):
            p = part.strip()
            if p.startswith("json"):
                return p[4:].strip()
            elif p.startswith("{") or p.startswith("["):
                return p.strip()
    return text

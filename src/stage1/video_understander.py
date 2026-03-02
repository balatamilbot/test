"""
Stage 1 Orchestrator: Video → Structured Descriptor
"""
import json
import time
from pathlib import Path
from loguru import logger

from src.stage1.frame_extractor import extract_frames, select_representative_frames
from src.stage1.transcriber import transcribe_audio
from src.stage1.gemini_analyzer import translate_to_english, generate_video_descriptor
from src.utils.config import config


def understand_video(video_path: Path, use_cache: bool = True) -> dict:
    """
    Full Stage 1 pipeline for a single video.
    Returns a rich descriptor dict.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Cache check
    cache_path = config.DESCRIPTORS_DIR / f"{video_path.stem}_descriptor.json"
    if use_cache and cache_path.exists():
        logger.info(f"Cache hit: {video_path.name}")
        with open(cache_path) as f:
            return json.load(f)

    logger.info(f"=== Stage 1: Understanding {video_path.name} ===")
    start = time.time()

    # 1a. Extract frames
    frame_dir = config.FRAMES_DIR / video_path.stem
    all_frames = extract_frames(video_path, frame_dir, fps=config.FRAMES_PER_SEC)
    selected_frames = select_representative_frames(all_frames, config.MAX_FRAMES_FOR_LLM)

    # 1b. Transcribe audio (ElevenLabs Scribe v2)
    transcript_data = transcribe_audio(video_path)

    # 1c. Translate if non-English
    translated_data = translate_to_english(
        transcript_data["transcript"],
        transcript_data["language_code"],
        transcript_data["language_name"]
    )

    # 1d. Gemini 2.5 Pro video descriptor
    descriptor = generate_video_descriptor(selected_frames, transcript_data, translated_data)

    # Attach metadata
    descriptor["_meta"] = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "frame_count": len(all_frames),
        "frames_sent_to_llm": len(selected_frames),
        "language_code": transcript_data["language_code"],
        "language_name": transcript_data["language_name"],
        "transcript_raw": transcript_data["transcript"],
        "transcript_english": translated_data.get("translated_transcript", transcript_data["transcript"]),
        "tone_analysis": translated_data.get("tone_analysis", {}),
        "translation_notes": translated_data.get("translation_notes", ""),
        "processing_time_sec": round(time.time() - start, 1)
    }

    # Save descriptor
    with open(cache_path, "w") as f:
        json.dump(descriptor, f, indent=2)
    logger.info(f"Stage 1 complete in {descriptor['_meta']['processing_time_sec']}s → {cache_path.name}")

    return descriptor


def understand_batch(video_paths: list[Path], use_cache: bool = True) -> list[dict]:
    """Process multiple videos sequentially."""
    results = []
    for i, vp in enumerate(video_paths):
        logger.info(f"Processing {i+1}/{len(video_paths)}: {Path(vp).name}")
        try:
            desc = understand_video(vp, use_cache=use_cache)
            results.append({"video": str(vp), "descriptor": desc, "status": "ok"})
        except Exception as e:
            logger.error(f"Failed {vp}: {e}")
            results.append({"video": str(vp), "descriptor": {}, "status": "error", "error": str(e)})
        # Small delay between Gemini calls to respect rate limits
        if i < len(video_paths) - 1:
            time.sleep(3)
    return results

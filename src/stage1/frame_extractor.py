"""Extract keyframes from a video using ffmpeg."""
import subprocess
from pathlib import Path
from loguru import logger
from src.utils.config import config


def extract_frames(video_path: Path, output_dir: Path, fps: float = 1.0) -> list[Path]:
    """Extract frames at given fps. Returns sorted list of frame paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for f in output_dir.glob("*.jpg"):
        f.unlink()

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps},scale=512:-1",
        "-q:v", "2",
        str(output_dir / "frame_%04d.jpg"),
        "-y", "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback: extract fixed number of frames using select filter
        logger.warning(f"ffmpeg fps method failed, using select fallback: {result.stderr[:100]}")
        return _extract_fixed_frames(video_path, output_dir, n=8)

    frames = sorted(output_dir.glob("frame_*.jpg"))
    if not frames:
        logger.warning("No frames extracted with fps method, using select fallback")
        return _extract_fixed_frames(video_path, output_dir, n=8)

    logger.info(f"Extracted {len(frames)} frames from {video_path.name}")
    return frames


def _extract_fixed_frames(video_path: Path, output_dir: Path, n: int = 8) -> list[Path]:
    """Extract exactly N frames evenly spaced through the video."""
    for f in output_dir.glob("*.jpg"):
        f.unlink()

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"select='not(mod(n,max(1,floor(t/{n}*10)/10)))',scale=512:-1",
        "-vsync", "vfr",
        "-q:v", "2",
        str(output_dir / "frame_%04d.jpg"),
        "-y", "-loglevel", "error"
    ]
    # Simpler approach: just seek to N timestamps
    result = subprocess.run(cmd, capture_output=True, text=True)

    frames = sorted(output_dir.glob("frame_*.jpg"))
    if not frames:
        # Last resort: extract first frame
        cmd2 = [
            "ffmpeg", "-i", str(video_path),
            "-vf", "scale=512:-1", "-frames:v", "1",
            str(output_dir / "frame_0001.jpg"),
            "-y", "-loglevel", "error"
        ]
        subprocess.run(cmd2, capture_output=True, text=True)
        frames = sorted(output_dir.glob("frame_*.jpg"))

    logger.info(f"Extracted {len(frames)} frames (fixed method) from {video_path.name}")
    return frames


def select_representative_frames(frames: list[Path], max_frames: int = 8) -> list[Path]:
    """Evenly sample up to max_frames from the full frame list."""
    if len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    indices = [int(i * step) for i in range(max_frames)]
    return [frames[i] for i in indices]

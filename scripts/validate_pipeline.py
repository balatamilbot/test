"""
Validation script — run the full pipeline on all labeled videos
and report accuracy vs ground truth.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.pipeline import classify, print_summary
from src.utils.config import config

# Ground truth labels
GROUND_TRUTH = {
    # Coding tutorials
    "Junior Vs Senior Frontend  developer  programming javascript html coding css html5 webdevelopment 💻🌐.mp4": "policy_coding_tutorial",
    "Junior vs senior python developer 🐍 ｜ #python #coding #programming #shorts  @Codingknowledge-yt.mp4": "policy_coding_tutorial",
    "🔐 Simple Sign In Form UI using HTML & CSS #webdevelopment #coding #htmlcss #shorts.mp4": "policy_coding_tutorial",
    "The best thing you can do with JavaScript #javascript #programming.mp4": "policy_coding_tutorial",
    "Why C++ is 80% More Difficult Than Python ｜ Coding Comparison.mp4": "policy_coding_tutorial",
    # Outdoor nature
    "nature_shorts.mp4": "policy_low_interaction_outdoor_video",
    "norway_outdoor.mp4": "policy_low_interaction_outdoor_video",
    "sunset.mp4": "policy_low_interaction_outdoor_video",
    "sun_set_shorts.mp4": "policy_low_interaction_outdoor_video",
    "water_fall.mp4": "policy_low_interaction_outdoor_video",
}


def main():
    base = config.POLICY_BASE_DIR
    video_paths = []

    for folder in base.iterdir():
        if folder.is_dir():
            for vf in folder.glob("*.mp4"):
                video_paths.append(vf)

    logger.info(f"Found {len(video_paths)} videos to validate")

    results = []
    correct = 0
    total = 0

    for vp in video_paths:
        result = classify(vp, use_cache=True)
        results.append(result)

        gt = GROUND_TRUTH.get(vp.name)
        if gt:
            total += 1
            match = result["tag"] == gt
            if match:
                correct += 1
            icon = "✅" if match else "❌"
            print(f"{icon} {vp.name[:50]:<50} | predicted={result['tag']:<40} | gt={gt}")

    print_summary(results)

    if total > 0:
        print(f"\n{'='*60}")
        print(f"ACCURACY: {correct}/{total} = {correct/total:.0%}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()

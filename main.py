"""
Video Classifier — main entry point.
Usage:
  uv run main.py ingest          # Ingest all policies into Neo4j
  uv run main.py classify <video> # Classify a single video
  uv run main.py validate        # Validate on all labeled samples
  uv run main.py hitl            # Show HITL review queue
  uv run main.py review <id>     # Review a specific result
"""
import sys
import json
from pathlib import Path
from loguru import logger

# Configure logger
logger.remove()
logger.add(sys.stderr, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")
logger.add("data/pipeline.log", level="DEBUG", rotation="10 MB")


def cmd_ingest():
    """Ingest all policies from disk into Neo4j."""
    from src.stage2.graph_schema import init_schema
    from src.stage2.policy_parser import load_policies_from_disk
    from src.stage2.graph_builder import upsert_policy_graph, get_policy_version

    print("\n=== POLICY INGESTION ===")
    init_schema()
    policies = load_policies_from_disk()

    for pol in policies:
        if not pol.get("parsed"):
            logger.warning(f"Skipping {pol['name']} — parse failed")
            continue
        current_ver = get_policy_version(pol["name"])
        upsert_policy_graph(pol["parsed"], pol["text"], pol["path"], version=current_ver + 1)
        print(f"  ✅ {pol['name']} ingested (v{current_ver + 1})")

    print(f"\n✅ {len(policies)} policies ingested into Neo4j")

    # Print graph summary
    from neo4j import GraphDatabase
    from src.utils.config import config
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as s:
        counts = s.run("""
            MATCH (p:Policy) WITH count(p) AS policies
            MATCH (c:Condition) WITH policies, count(c) AS conditions
            MATCH (ft:FeatureTag) WITH policies, conditions, count(ft) AS features
            RETURN policies, conditions, features
        """).single()
        print(f"\nNeo4j Graph Summary:")
        print(f"  Policies:   {counts['policies']}")
        print(f"  Conditions: {counts['conditions']}")
        print(f"  Features:   {counts['features']}")
    driver.close()


def cmd_classify(video_path: str):
    """Classify a single video."""
    from src.pipeline import classify
    result = classify(video_path, use_cache=False)
    return result


def cmd_validate():
    """Run pipeline on all labeled sample videos and report accuracy."""
    from src.pipeline import classify, print_summary
    from src.utils.config import config

    LABELED = {
        # coding_tutorial videos
        "Junior Vs Senior Frontend  developer  programming javascript html coding css html5 webdevelopment 💻🌐.mp4": "policy_coding_tutorial",
        "Junior vs senior python developer 🐍 ｜ #python #coding #programming #shorts  @Codingknowledge-yt.mp4": "policy_coding_tutorial",
        "🔐 Simple Sign In Form UI using HTML & CSS #webdevelopment #coding #htmlcss #shorts.mp4": "policy_coding_tutorial",
        "The best thing you can do with JavaScript #javascript #programming.mp4": "policy_coding_tutorial",
        "Why C++ is 80% More Difficult Than Python ｜ Coding Comparison.mp4": "policy_coding_tutorial",
        # outdoor_nature videos
        "nature_shorts.mp4": "policy_low_interaction_outdoor_video",
        "norway_outdoor.mp4": "policy_low_interaction_outdoor_video",
        "sunset.mp4": "policy_low_interaction_outdoor_video",
        "sun_set_shorts.mp4": "policy_low_interaction_outdoor_video",
        "water_fall.mp4": "policy_low_interaction_outdoor_video",
    }

    base = config.POLICY_BASE_DIR
    video_dir_map = {
        "policy_coding_tutorial": base / "coding_tutorial",
        "policy_low_interaction_outdoor_video": base / "outdoor_nature",
    }

    print(f"\n{'='*60}")
    print(f"VALIDATION RUN — {len(LABELED)} labeled videos")
    print(f"{'='*60}\n")

    results = []
    correct = 0
    total = 0

    for filename, expected_tag in LABELED.items():
        video_path = video_dir_map[expected_tag] / filename
        if not video_path.exists():
            logger.warning(f"Not found: {video_path}")
            continue

        try:
            r = classify(str(video_path), use_cache=True)
            predicted = r["tag"]
            is_correct = predicted == expected_tag
            if is_correct:
                correct += 1
            total += 1

            icon = "✅" if is_correct else "❌"
            print(f"{icon} {filename[:50]}")
            print(f"   Expected:  {expected_tag}")
            print(f"   Predicted: {predicted} ({r['confidence']:.0%})")
            if not is_correct:
                print(f"   Reasoning: {r['reasoning']}")
            print()
            results.append({**r, "expected": expected_tag, "correct": is_correct})

        except Exception as e:
            logger.error(f"Error on {filename}: {e}")
            total += 1
            results.append({"video": filename, "expected": expected_tag, "correct": False, "error": str(e)})

    print(f"\n{'='*60}")
    print(f"ACCURACY: {correct}/{total} = {correct/total:.1%}" if total > 0 else "No results")
    print(f"{'='*60}")

    # Save validation report
    report_path = config.RESULTS_DIR / "validation_report.json"
    with open(report_path, "w") as f:
        json.dump({"accuracy": correct/total if total else 0, "results": results}, f, indent=2)
    print(f"\nReport saved: {report_path}")
    return results


def cmd_hitl():
    """Show HITL review queue."""
    from src.feedback.results_store import get_hitl_queue

    queue = get_hitl_queue()
    if not queue:
        print("\n✅ HITL queue is empty — all classified with high confidence.")
        return

    print(f"\n{'='*60}")
    print(f"HITL REVIEW QUEUE — {len(queue)} items")
    print(f"{'='*60}")
    for item in queue:
        print(f"\nID: {item['id']} | Status: {item['status']}")
        print(f"  Video:      {item['video_name']}")
        print(f"  Tag:        {item['tag']} ({item['confidence']:.0%})")
        print(f"  Reasoning:  {item['reasoning'][:120]}...")
        if item['safety_flag']:
            print(f"  ⚠️  SAFETY FLAG: {item['safety_details']}")


def cmd_review(classification_id: int):
    """Interactive review of a queued item."""
    from src.feedback.results_store import get_hitl_queue, apply_correction
    import sqlite3
    from src.utils.config import config

    DB_PATH = config.DATA_DIR / "results.db"
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM classifications WHERE id=?", (classification_id,))
    row = c.fetchone()
    conn.close()

    if not row:
        print(f"No classification found with id={classification_id}")
        return

    row = dict(row)
    print(f"\n{'='*60}")
    print(f"REVIEWING: {row['video_name']}")
    print(f"{'='*60}")
    print(f"Predicted Tag: {row['tag']} ({row['confidence']:.0%})")
    print(f"Reasoning: {row['reasoning']}")
    print(f"Evidence: {row['policy_evidence']}")
    if row['safety_flag']:
        print(f"⚠️ SAFETY: {row['safety_details']}")

    print("\n[A] Approve  [C] Correct  [S] Skip")
    choice = input("Action: ").strip().upper()

    if choice == "A":
        apply_correction(classification_id, row['tag'], "human_approved")
        print("✅ Approved")
    elif choice == "C":
        new_tag = input("Correct tag: ").strip()
        note = input("Note (optional): ").strip()
        apply_correction(classification_id, new_tag, note)
        print(f"✅ Corrected to: {new_tag}")
    else:
        print("Skipped")


if __name__ == "__main__":
    args = sys.argv[1:]

    if not args or args[0] == "help":
        print(__doc__)
    elif args[0] == "ingest":
        cmd_ingest()
    elif args[0] == "classify":
        if len(args) < 2:
            print("Usage: uv run main.py classify <video_path>")
        else:
            cmd_classify(args[1])
    elif args[0] == "validate":
        cmd_validate()
    elif args[0] == "hitl":
        cmd_hitl()
    elif args[0] == "review":
        if len(args) < 2:
            print("Usage: uv run main.py review <id>")
        else:
            cmd_review(int(args[1]))
    else:
        print(f"Unknown command: {args[0]}")
        print(__doc__)

"""
Main pipeline orchestrator.
Runs Stage 1 → Stage 2 → Stage 3 → Store for a single video or batch.
"""
import json
import time
from pathlib import Path
from loguru import logger

from src.stage1.video_understander import understand_video
from src.stage2.graph_retriever import retrieve_candidate_policies
from src.stage3.classifier import classify_video
from src.feedback.results_store import save_result, get_hitl_queue
from src.utils.config import config


def classify(video_path: str | Path, use_cache: bool = True, verbose: bool = True) -> dict:
    """
    Full pipeline: video → tag.
    Returns complete result dict.
    """
    video_path = Path(video_path)
    logger.info(f"\n{'='*60}")
    logger.info(f"CLASSIFYING: {video_path.name}")
    logger.info(f"{'='*60}")
    start = time.time()

    # Stage 1: Video Understanding
    descriptor = understand_video(video_path, use_cache=use_cache)

    # Stage 2: Graph Retrieval
    retrieval = retrieve_candidate_policies(descriptor)

    # Stage 3: LLM Classification
    # TODO: inject feedback examples here when feedback store has data
    classification = classify_video(descriptor, retrieval)

    # Store result
    result_id = save_result(str(video_path), descriptor, retrieval, classification)

    elapsed = round(time.time() - start, 1)

    result = {
        "id": result_id,
        "video": video_path.name,
        "tag": classification["tag"],
        "confidence": classification["confidence"],
        "reasoning": classification["reasoning"],
        "policy_evidence": classification.get("policy_evidence", []),
        "failed_conditions": classification.get("failed_conditions", []),
        "safety_flag": classification.get("safety_flag", False),
        "graph_candidates": [
            {"policy": c["policy_name"], "coverage": c["coverage_score"]}
            for c in retrieval.get("candidate_policies", [])
        ],
        "status": "auto_approved" if classification["confidence"] >= config.CONFIDENCE_AUTO_APPROVE else "needs_review",
        "processing_time_sec": elapsed
    }

    if verbose:
        print(f"\n{'─'*50}")
        print(f"VIDEO:      {result['video']}")
        print(f"TAG:        {result['tag']}")
        print(f"CONFIDENCE: {result['confidence']:.0%}")
        print(f"STATUS:     {result['status']}")
        print(f"REASONING:  {result['reasoning']}")
        if result['graph_candidates']:
            print(f"GRAPH CANDIDATES:")
            for c in result['graph_candidates']:
                print(f"  - {c['policy']}: {c['coverage']:.0%} coverage")
        if result['safety_flag']:
            print(f"⚠️  SAFETY FLAG: {classification.get('safety_details')}")
        print(f"TIME:       {elapsed}s")
        print(f"{'─'*50}\n")

    return result


def classify_batch(video_paths: list[Path], use_cache: bool = True) -> list[dict]:
    """Classify multiple videos sequentially."""
    results = []
    for i, vp in enumerate(video_paths):
        logger.info(f"\nBatch {i+1}/{len(video_paths)}")
        try:
            r = classify(vp, use_cache=use_cache)
            results.append(r)
        except Exception as e:
            logger.error(f"Failed {vp}: {e}")
            results.append({"video": Path(vp).name, "tag": "error", "error": str(e)})
        if i < len(video_paths) - 1:
            time.sleep(5)  # Rate limit buffer
    return results


def print_summary(results: list[dict]):
    print(f"\n{'='*60}")
    print(f"BATCH CLASSIFICATION SUMMARY ({len(results)} videos)")
    print(f"{'='*60}")
    for r in results:
        status_icon = "✅" if r.get("confidence", 0) >= config.CONFIDENCE_AUTO_APPROVE else "👀"
        safety_icon = "⚠️" if r.get("safety_flag") else ""
        print(f"{status_icon}{safety_icon} [{r.get('tag','?'):<40}] {r.get('confidence',0):.0%}  {r.get('video','')}")

    tags = {}
    for r in results:
        t = r.get("tag", "error")
        tags[t] = tags.get(t, 0) + 1
    print(f"\nTag distribution: {tags}")

    needs_review = [r for r in results if r.get("status") == "needs_review"]
    print(f"Auto-approved: {len(results) - len(needs_review)}/{len(results)}")
    print(f"Needs review:  {len(needs_review)}/{len(results)}")

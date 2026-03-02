"""
Stage 3: Final LLM classification using Gemini 2.5 Pro.
"""
import json
from loguru import logger
from src.utils.gemini_client import generate, strip_json
from src.utils.config import config


def build_prompt(descriptor: dict, retrieval: dict, feedback_examples: list = None) -> str:
    candidates = retrieval.get("candidate_policies", [])
    features = retrieval.get("activated_features", [])

    policy_blocks = []
    for c in candidates:
        excl_note = f"\n⚠️ EXCLUSIONS TRIGGERED: {c['triggered_exclusions']}" if c["triggered_exclusions"] else ""
        policy_blocks.append(
            f"[POLICY: {c['policy_name']} | graph_coverage={c['coverage_score']:.0%} | "
            f"required={c['total_required_conditions']} conditions]\n"
            f"Description: {c['policy_description']}\n\n"
            f"Graph Evidence:\n" + "\n".join(c["evidence_paths"]) + excl_note +
            f"\n\nFull Policy:\n{c['policy_text']}\n[END POLICY: {c['policy_name']}]"
        )

    examples_text = ""
    if feedback_examples:
        ex_parts = [
            f"- Descriptor: {ex.get('summary','')} → Correct tag: {ex['tag']} (note: {ex.get('note','')})"
            for ex in feedback_examples[:3]
        ]
        examples_text = "\nSIMILAR PAST CORRECTIONS:\n" + "\n".join(ex_parts)

    meta = descriptor.get("_meta", {})
    transcript = meta.get("transcript_english") or descriptor.get("transcript_summary", "")
    tone = meta.get("tone_analysis", {})

    return f"""You are a precise video content classifier. Make the FINAL tag decision.

VIDEO DESCRIPTOR:
{json.dumps({k:v for k,v in descriptor.items() if k != '_meta'}, indent=2)}

TRANSCRIPT (English): {transcript or "[No speech]"}
TONE ANALYSIS: {json.dumps(tone)}
ACTIVATED FEATURES: {features}

CANDIDATE POLICIES:
{chr(10).join(policy_blocks) if policy_blocks else "No candidates found."}
{examples_text}

RULES:
1. Verify ALL required conditions are truly met
2. Any triggered exclusion disqualifies a policy
3. Audio content (bullying, hate speech, harassment) can override visual classification
4. Safety violations take priority — if bullying/harassment detected, check for a safety policy first
5. If nothing fits well, return out_of_scope

Return ONLY valid JSON:
{{
  "tag": "<policy_name or out_of_scope>",
  "confidence": 0.0,
  "reasoning": "2-3 sentence explanation",
  "policy_evidence": ["condition that matched..."],
  "failed_conditions": ["condition that did not match..."],
  "out_of_scope_reason": null,
  "safety_flag": false,
  "safety_details": null
}}"""


def classify_video(descriptor: dict, retrieval: dict, feedback_examples: list = None) -> dict:
    logger.info("Stage 3: LLM classification...")

    if not retrieval.get("candidate_policies"):
        return {
            "tag": "out_of_scope", "confidence": 0.95,
            "reasoning": "No policy conditions matched in graph retrieval.",
            "policy_evidence": [], "failed_conditions": [],
            "out_of_scope_reason": "No feature overlap with any policy.",
            "safety_flag": False, "safety_details": None,
            "stage3_model": config.GEMINI_MODEL
        }

    prompt = build_prompt(descriptor, retrieval, feedback_examples)
    text = generate(config.GEMINI_MODEL, prompt)
    result = json.loads(strip_json(text))

    result["confidence"] = float(result.get("confidence", 0.5))
    result["stage3_model"] = config.GEMINI_MODEL

    # Safety override check
    safety = descriptor.get("safety_signals", {})
    if safety.get("bullying_detected") or safety.get("harassment_detected"):
        safety_policy = next(
            (c["policy_name"] for c in retrieval.get("candidate_policies", [])
             if any(x in c["policy_name"] for x in ["bully", "safety", "harass"])), None)
        if safety_policy and not result.get("safety_flag"):
            result["safety_flag"] = True
            result["safety_details"] = "Bullying/harassment signals detected"

    logger.info(f"Stage 3: tag={result['tag']}, confidence={result['confidence']:.2f}")
    return result

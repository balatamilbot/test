"""
Parse policy prose into structured graph data using Gemini.
Policy authors write plain text — structure is extracted automatically.
"""
import json
import time
from pathlib import Path
from loguru import logger
from src.utils.gemini_client import generate, strip_json
from src.utils.config import config

PARSE_PROMPT = """You are a policy structure extractor. Parse this video classification policy document into structured graph components.

POLICY DOCUMENT:
{policy_text}

POLICY NAME: {policy_name}

Extract ALL conditions, signals, features, and categories. Be thorough.

Return ONLY valid JSON (no markdown, no extra text):
{{
  "policy_name": "{policy_name}",
  "description": "one sentence description",
  "content_category": "primary category (e.g. educational_technology, outdoor_nature, safety_violation, etc.)",
  "required_conditions": [
    {{
      "name": "snake_case_name",
      "description": "what this condition means",
      "condition_type": "visual|audio|behavioral|structural|content",
      "detected_by_features": ["feature_tag_1", "feature_tag_2"]
    }}
  ],
  "optional_signals": [
    {{
      "name": "snake_case_name",
      "description": "what this signal means",
      "signal_type": "presence|absence|level|behavioral",
      "detected_by_features": ["feature_tag_1"]
    }}
  ],
  "exclusion_conditions": [
    {{
      "name": "snake_case_name",
      "description": "what would EXCLUDE a video from this policy",
      "detected_by_features": ["feature_tag_1"]
    }}
  ],
  "feature_tags": [
    {{
      "name": "snake_case_name",
      "description": "specific detectable feature",
      "feature_type": "visual|audio|behavioral|semantic|safety"
    }}
  ],
  "safety_relevant": false,
  "notes": "important edge cases or nuances"
}}"""


def parse_policy(policy_name: str, policy_text: str) -> dict:
    prompt = PARSE_PROMPT.format(policy_text=policy_text, policy_name=policy_name)
    logger.info(f"Parsing policy: {policy_name}")
    text = generate(config.GEMINI_MODEL, prompt)
    parsed = json.loads(strip_json(text))
    logger.info(f"Parsed '{policy_name}': {len(parsed.get('required_conditions',[]))} required, "
                f"{len(parsed.get('exclusion_conditions',[]))} exclusions, "
                f"{len(parsed.get('feature_tags',[]))} features")
    return parsed


def load_policies_from_disk() -> list[dict]:
    base = config.POLICY_BASE_DIR
    policies = []
    for txt_file in sorted(base.rglob("policy_*.txt")):
        policy_name = txt_file.stem
        policy_text = txt_file.read_text(encoding="utf-8")
        parsed = parse_policy(policy_name, policy_text)
        policies.append({"name": policy_name, "text": policy_text, "path": str(txt_file), "parsed": parsed})
        time.sleep(3)
    logger.info(f"Loaded and parsed {len(policies)} policies")
    return policies

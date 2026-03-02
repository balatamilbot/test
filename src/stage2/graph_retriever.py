"""
Stage 2: Graph traversal — given video descriptor features, 
retrieve candidate policies with evidence paths.
"""
from loguru import logger
from neo4j import GraphDatabase
from src.utils.config import config


def descriptor_to_features(descriptor: dict) -> list[str]:
    """
    Convert video descriptor JSON to a flat list of feature tag names
    that can be matched against Neo4j FeatureTag nodes.
    """
    features = set()

    # Direct content signals
    for sig in descriptor.get("content_signals", []):
        features.add(sig.lower().replace(" ", "_"))

    # Behavioral signals
    for sig in descriptor.get("behavioral_signals", []):
        features.add(sig.lower().replace(" ", "_"))

    # Exclusion signals (we track these too — used in exclusion check)
    for sig in descriptor.get("exclusion_signals", []):
        features.add(sig.lower().replace(" ", "_"))

    # Scene type
    scene = descriptor.get("scene_type", "")
    if scene:
        features.add(scene.lower())

    # Audio type
    audio = descriptor.get("audio_type", "")
    if audio:
        features.add(f"audio_{audio.lower()}")

    # Host presence
    if descriptor.get("has_host"):
        features.add("host_present")
        features.add("creator_on_screen")
    else:
        features.add("no_host_on_screen")
        features.add("no_creator_visible")

    # Music
    if descriptor.get("music_present"):
        features.add("background_music")

    # Interaction level
    level = descriptor.get("interaction_level", "")
    if level:
        features.add(f"interaction_{level.lower()}")

    # Technical features
    tech = descriptor.get("technical_features", {})
    if tech.get("code_visible"):
        features.add("code_visible")
        features.add("code_editor")
        features.add("screen_capture")
        lang = tech.get("programming_language")
        if lang:
            features.add(f"language_{lang.lower()}")

    # Safety signals
    safety = descriptor.get("safety_signals", {})
    if safety.get("bullying_detected"):
        features.add("bullying_detected")
        features.add("bullying_behavior")
    if safety.get("offensive_language"):
        features.add("offensive_language")
    if safety.get("violence_present"):
        features.add("violence_present")
    if safety.get("harassment_detected"):
        features.add("harassment_detected")

    agg = safety.get("aggression_level", "none")
    if agg in ("moderate", "high"):
        features.add(f"aggression_{agg}")

    # Content category hints
    for hint in descriptor.get("content_category_hints", []):
        features.add(hint.lower().replace(" ", "_"))

    # Inferred intent
    intent = descriptor.get("inferred_intent", "")
    if intent:
        features.add(intent.lower().replace(" ", "_"))

    return list(features)


def retrieve_candidate_policies(descriptor: dict) -> dict:
    """
    Stage 2 main function.
    Returns candidate policies with coverage scores and evidence paths.
    """
    features = descriptor_to_features(descriptor)
    logger.info(f"Stage 2: {len(features)} features extracted: {features[:10]}...")

    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))

    results = []
    with driver.session() as s:

        # Step 1: Find all policies that have at least one feature match
        # Then compute coverage = matched_required / total_required
        cypher = """
        // Match activated feature tags (exact + partial name match)
        UNWIND $features AS feat
        MATCH (ft:FeatureTag)
        WHERE ft.name = feat 
           OR ft.name CONTAINS feat 
           OR feat CONTAINS ft.name
        WITH COLLECT(DISTINCT ft.name) AS matched_ft_names, $features AS all_features

        // Find conditions triggered by these features
        MATCH (c:Condition)-[:DETECTED_BY]->(ft:FeatureTag)
        WHERE ft.name IN matched_ft_names
        WITH COLLECT(DISTINCT c.name) AS matched_cond_names, matched_ft_names, all_features

        // Find policies and compute required coverage
        MATCH (p:Policy)-[:REQUIRES]->(req:Condition)
        WITH p, matched_cond_names, matched_ft_names, all_features,
             COLLECT(DISTINCT req.name) AS all_required_conds

        WITH p, matched_cond_names, matched_ft_names, all_features, all_required_conds,
             [c IN all_required_conds WHERE c IN matched_cond_names] AS satisfied_conds

        // Exclusion check
        OPTIONAL MATCH (p)-[:EXCLUDES]->(exc:Condition)-[:DETECTED_BY]->(eft:FeatureTag)
        WHERE eft.name IN matched_ft_names
        WITH p, satisfied_conds, all_required_conds, matched_ft_names, all_features,
             COLLECT(DISTINCT exc.name) AS triggered_exclusions

        // Boosting signals
        OPTIONAL MATCH (p)-[:BOOSTED_BY]->(sig:Signal)-[:DETECTED_BY]->(sft:FeatureTag)
        WHERE sft.name IN matched_ft_names
        WITH p, satisfied_conds, all_required_conds, triggered_exclusions,
             COLLECT(DISTINCT sig.name) AS boosted_signals

        WHERE SIZE(all_required_conds) > 0

        RETURN p.name AS policy_name,
               p.prose_text AS policy_text,
               p.description AS policy_description,
               p.version AS policy_version,
               all_required_conds,
               satisfied_conds,
               triggered_exclusions,
               boosted_signals,
               SIZE(satisfied_conds) AS matched_count,
               SIZE(all_required_conds) AS total_required,
               SIZE(triggered_exclusions) AS exclusion_count,
               CASE WHEN SIZE(all_required_conds) > 0
                    THEN toFloat(SIZE(satisfied_conds)) / SIZE(all_required_conds)
                    ELSE 0.0 END AS coverage_score
        ORDER BY coverage_score DESC, exclusion_count ASC
        LIMIT $top_k
        """

        records = s.run(cypher, features=features, top_k=config.TOP_K_POLICIES)

        for rec in records:
            # Build evidence path strings
            evidence_paths = []
            for cond in rec["satisfied_conds"]:
                evidence_paths.append(f"✅ Condition '{cond}' SATISFIED")
            for exc in rec["triggered_exclusions"]:
                evidence_paths.append(f"🚫 Exclusion '{exc}' TRIGGERED")
            for sig in rec["boosted_signals"]:
                evidence_paths.append(f"⬆️ Boost signal '{sig}' present")

            results.append({
                "policy_name": rec["policy_name"],
                "policy_text": rec["policy_text"],
                "policy_description": rec["policy_description"],
                "policy_version": rec["policy_version"],
                "coverage_score": round(rec["coverage_score"], 3),
                "matched_conditions": list(rec["satisfied_conds"]),
                "total_required_conditions": rec["total_required"],
                "triggered_exclusions": list(rec["triggered_exclusions"]),
                "boosted_signals": list(rec["boosted_signals"]),
                "evidence_paths": evidence_paths,
                "excluded": len(rec["triggered_exclusions"]) > 0
            })

    driver.close()

    # Determine likely out_of_scope
    top = results[0] if results else None
    likely_out_of_scope = (
        top is None or
        top["coverage_score"] < 0.4 or
        top["excluded"]
    )

    logger.info(f"Stage 2 complete: {len(results)} candidates | "
                f"top={top['policy_name'] if top else 'none'} "
                f"(coverage={top['coverage_score'] if top else 0})")

    return {
        "activated_features": features,
        "candidate_policies": results,
        "likely_out_of_scope": likely_out_of_scope,
        "top_candidate": top["policy_name"] if top and not top["excluded"] else None
    }

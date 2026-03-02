"""
Build and maintain the Neo4j policy graph.
Upserts nodes and edges from parsed policy data.
"""
from loguru import logger
from neo4j import GraphDatabase
from src.utils.config import config


def upsert_policy_graph(parsed: dict, policy_text: str, policy_path: str, version: int = 1):
    """
    Write parsed policy structure into Neo4j.
    Uses MERGE so re-ingestion is idempotent.
    """
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    policy_name = parsed["policy_name"]

    with driver.session() as s:
        # 1. Create/update Policy node
        s.run("""
            MERGE (p:Policy {name: $name})
            SET p.description = $description,
                p.prose_text = $prose_text,
                p.policy_path = $policy_path,
                p.content_category = $category,
                p.safety_relevant = $safety,
                p.version = $version,
                p.notes = $notes
        """, name=policy_name,
             description=parsed.get("description", ""),
             prose_text=policy_text,
             policy_path=policy_path,
             category=parsed.get("content_category", ""),
             safety=parsed.get("safety_relevant", False),
             version=version,
             notes=parsed.get("notes", ""))

        # 2. ContentCategory node
        cat = parsed.get("content_category", "")
        if cat:
            s.run("""
                MERGE (cat:ContentCategory {name: $cat})
                WITH cat
                MATCH (p:Policy {name: $policy})
                MERGE (p)-[:BELONGS_TO]->(cat)
            """, cat=cat, policy=policy_name)

        # 3. FeatureTag nodes (create all first)
        for ft in parsed.get("feature_tags", []):
            s.run("""
                MERGE (ft:FeatureTag {name: $name})
                SET ft.description = $desc, ft.feature_type = $ftype
            """, name=ft["name"], desc=ft.get("description", ""), ftype=ft.get("feature_type", ""))

        # 4. Required Condition nodes + edges
        for cond in parsed.get("required_conditions", []):
            s.run("""
                MERGE (c:Condition {name: $name})
                SET c.description = $desc, c.condition_type = $ctype
            """, name=cond["name"], desc=cond.get("description", ""), ctype=cond.get("condition_type", ""))

            s.run("""
                MATCH (p:Policy {name: $policy})
                MATCH (c:Condition {name: $cond})
                MERGE (p)-[:REQUIRES]->(c)
            """, policy=policy_name, cond=cond["name"])

            for ft_name in cond.get("detected_by_features", []):
                s.run("""
                    MERGE (ft:FeatureTag {name: $ft_name})
                    WITH ft
                    MATCH (c:Condition {name: $cond})
                    MERGE (c)-[:DETECTED_BY]->(ft)
                """, ft_name=ft_name, cond=cond["name"])

        # 5. Optional Signal nodes + edges
        for sig in parsed.get("optional_signals", []):
            s.run("""
                MERGE (s:Signal {name: $name})
                SET s.description = $desc, s.signal_type = $stype
            """, name=sig["name"], desc=sig.get("description", ""), stype=sig.get("signal_type", ""))

            s.run("""
                MATCH (p:Policy {name: $policy})
                MATCH (s:Signal {name: $sig})
                MERGE (p)-[:BOOSTED_BY]->(s)
            """, policy=policy_name, sig=sig["name"])

            for ft_name in sig.get("detected_by_features", []):
                s.run("""
                    MERGE (ft:FeatureTag {name: $ft_name})
                    WITH ft
                    MATCH (s:Signal {name: $sig})
                    MERGE (s)-[:DETECTED_BY]->(ft)
                """, ft_name=ft_name, sig=sig["name"])

        # 6. Exclusion Condition nodes + edges
        for exc in parsed.get("exclusion_conditions", []):
            s.run("""
                MERGE (c:Condition {name: $name})
                SET c.description = $desc, c.condition_type = 'exclusion'
            """, name=exc["name"], desc=exc.get("description", ""))

            s.run("""
                MATCH (p:Policy {name: $policy})
                MATCH (c:Condition {name: $cond})
                MERGE (p)-[:EXCLUDES]->(c)
            """, policy=policy_name, cond=exc["name"])

            for ft_name in exc.get("detected_by_features", []):
                s.run("""
                    MERGE (ft:FeatureTag {name: $ft_name})
                    WITH ft
                    MATCH (c:Condition {name: $cond})
                    MERGE (c)-[:DETECTED_BY]->(ft)
                """, ft_name=ft_name, cond=exc["name"])

    driver.close()
    logger.info(f"Policy '{policy_name}' upserted into Neo4j (v{version})")


def get_policy_version(policy_name: str) -> int:
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as s:
        result = s.run("MATCH (p:Policy {name: $name}) RETURN p.version AS v", name=policy_name)
        rec = result.single()
        version = rec["v"] if rec else 0
    driver.close()
    return version or 0

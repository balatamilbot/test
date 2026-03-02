"""
One-time (and on-update) script to ingest all policies into Neo4j.
Run this before classifying any videos.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.stage2.graph_schema import init_schema
from src.stage2.policy_parser import load_policies_from_disk
from src.stage2.graph_builder import upsert_policy_graph, get_policy_version


def main():
    logger.info("=== Policy Ingestion ===")

    # Init Neo4j schema
    init_schema()

    # Load and parse all policies
    policies = load_policies_from_disk()

    if not policies:
        logger.error("No policy files found! Check POLICY_BASE_DIR in .env")
        return

    # Upsert each into Neo4j
    for pol in policies:
        parsed = pol["parsed"]
        if not parsed:
            logger.error(f"Failed to parse {pol['name']} — skipping")
            continue

        current_version = get_policy_version(pol["name"])
        new_version = current_version + 1
        upsert_policy_graph(parsed, pol["text"], pol["path"], version=new_version)

    logger.info(f"✅ {len(policies)} policies ingested into Neo4j")

    # Verify
    from neo4j import GraphDatabase
    from src.utils.config import config
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as s:
        r = s.run("""
            MATCH (p:Policy) 
            OPTIONAL MATCH (p)-[:REQUIRES]->(c:Condition)
            OPTIONAL MATCH (p)-[:EXCLUDES]->(e:Condition)
            RETURN p.name AS policy, count(DISTINCT c) AS required, count(DISTINCT e) AS exclusions
        """)
        print("\nNeo4j Graph Summary:")
        print(f"{'Policy':<45} {'Required':>10} {'Exclusions':>12}")
        print("-"*70)
        for rec in r:
            print(f"{rec['policy']:<45} {rec['required']:>10} {rec['exclusions']:>12}")
    driver.close()


if __name__ == "__main__":
    main()

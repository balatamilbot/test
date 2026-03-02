"""
Neo4j graph schema setup and constraints.
Run once to initialize the database.
"""
from loguru import logger
from neo4j import GraphDatabase
from src.utils.config import config


SCHEMA_QUERIES = [
    # Uniqueness constraints
    "CREATE CONSTRAINT policy_name IF NOT EXISTS FOR (p:Policy) REQUIRE p.name IS UNIQUE",
    "CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT signal_name IF NOT EXISTS FOR (s:Signal) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT category_name IF NOT EXISTS FOR (cat:ContentCategory) REQUIRE cat.name IS UNIQUE",
    "CREATE CONSTRAINT feature_name IF NOT EXISTS FOR (ft:FeatureTag) REQUIRE ft.name IS UNIQUE",
    # Indexes
    "CREATE INDEX policy_version IF NOT EXISTS FOR (p:Policy) ON (p.version)",
    "CREATE INDEX feature_type IF NOT EXISTS FOR (ft:FeatureTag) ON (ft.feature_type)",
]


def init_schema():
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as session:
        for q in SCHEMA_QUERIES:
            try:
                session.run(q)
            except Exception as e:
                logger.warning(f"Schema query skipped (may already exist): {e}")
    driver.close()
    logger.info("Neo4j schema initialized")


def clear_all_policies():
    """Drop all policy graph data. Use carefully."""
    driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
    with driver.session() as s:
        s.run("MATCH (n) WHERE n:Policy OR n:Condition OR n:Signal OR n:ContentCategory OR n:FeatureTag DETACH DELETE n")
    driver.close()
    logger.warning("All policy graph nodes cleared")

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env")

class Config:
    # API Keys
    ELEVENLABS_KEY: str = os.getenv("ELEVENLABS_KEY", "")
    GEMINI_KEY: str = os.getenv("GEMINI_KEY", "")

    # Neo4j
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "videoclassifier123")

    # Dirs
    POLICY_BASE_DIR: Path = Path(os.getenv("POLICY_BASE_DIR", "/home/balabot/Videos/data_shorts_video"))
    PROJECT_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_DIR / "data"
    FRAMES_DIR: Path = DATA_DIR / "frames"
    DESCRIPTORS_DIR: Path = DATA_DIR / "descriptors"
    RESULTS_DIR: Path = DATA_DIR / "results"

    # Models
    GEMINI_MODEL: str = "gemini-2.5-pro"
    GEMINI_FLASH_MODEL: str = "gemini-2.0-flash"

    # Pipeline
    FRAMES_PER_SEC: float = 1.0
    MAX_FRAMES_FOR_LLM: int = 8
    CONFIDENCE_AUTO_APPROVE: float = 0.85
    CONFIDENCE_HIGH_PRIORITY: float = 0.60
    TOP_K_POLICIES: int = 5

    @classmethod
    def ensure_dirs(cls):
        for d in [cls.FRAMES_DIR, cls.DESCRIPTORS_DIR, cls.RESULTS_DIR]:
            d.mkdir(parents=True, exist_ok=True)

config = Config()
config.ensure_dirs()

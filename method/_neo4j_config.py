"""Load Neo4j connection details from environment variables, optionally
auto-loading a `.env` file at the project root.

Usage in any method/*.py:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _neo4j_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE

The `.env` file (gitignored) lives at the project root and uses simple
KEY=VALUE syntax (Aura's downloadable credentials.txt format works directly):

    NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=...
    NEO4J_DATABASE=neo4j

Both NEO4J_USER and NEO4J_USERNAME are accepted (Aura uses the latter).
"""

import os
from pathlib import Path


def _load_dotenv() -> None:
    """If <project_root>/.env exists, parse KEY=VALUE lines into os.environ."""
    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        # Only set if not already in env (env wins over .env)
        os.environ.setdefault(key, value)


_load_dotenv()

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = (
    os.environ.get("NEO4J_USER")
    or os.environ.get("NEO4J_USERNAME")
    or "neo4j"
)
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")

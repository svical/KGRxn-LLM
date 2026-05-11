#!/usr/bin/env python3
"""
Execute Cypher statements from a file against Neo4j database.
Supports batch execution, progress tracking, and background running.

Connection details default to NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD /
NEO4J_DATABASE from the environment or a `.env` file at the project root
(see method/_neo4j_config.py). CLI flags still override.

Usage:
    python util/run_cypher.py <cypher_file> [options]

    # With .env configured, just:
    python util/run_cypher.py cypher_files/molecules_and_FG.cypher

    # Run in background with nohup:
    nohup python util/run_cypher.py cypher_files/reactions.cypher --batch-size 100 \
        > reactions_cypher.log 2>&1 &
"""

import argparse
import time
import sys
from pathlib import Path

try:
    from neo4j import GraphDatabase
except ImportError:
    print("Error: neo4j package not installed. Run: pip install neo4j")
    sys.exit(1)

# Pull defaults from .env / environment via shared loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "method"))
try:
    from _neo4j_config import (
        NEO4J_URI as _DEFAULT_URI,
        NEO4J_USER as _DEFAULT_USER,
        NEO4J_PASSWORD as _DEFAULT_PASSWORD,
        NEO4J_DATABASE as _DEFAULT_DATABASE,
    )
except ImportError:
    _DEFAULT_URI = "bolt://localhost:7687"
    _DEFAULT_USER = "neo4j"
    _DEFAULT_PASSWORD = ""
    _DEFAULT_DATABASE = "neo4j"


def load_cypher_statements(file_path: str) -> list[str]:
    """Load cypher statements from file, one per line."""
    statements = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('//'):  # Skip empty lines and comments
                statements.append(line)
    return statements


def execute_batch(tx, statements: list[str]):
    """Execute a batch of statements in a single transaction."""
    for stmt in statements:
        tx.run(stmt)


def run_cypher_file(
    uri: str,
    user: str,
    password: str,
    cypher_file: str,
    batch_size: int = 1000,
    start_from: int = 0,
    database: str = "neo4j"
):
    """Execute all cypher statements from a file."""

    print(f"Loading cypher file: {cypher_file}")
    statements = load_cypher_statements(cypher_file)
    total = len(statements)
    print(f"Total statements: {total}")

    if start_from > 0:
        statements = statements[start_from:]
        print(f"Starting from statement {start_from}")

    print(f"Connecting to Neo4j at {uri}...")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    try:
        # Verify connection
        driver.verify_connectivity()
        print("Connected successfully!")

        executed = start_from
        start_time = time.time()

        with driver.session(database=database) as session:
            for i in range(0, len(statements), batch_size):
                batch = statements[i:i + batch_size]

                try:
                    session.execute_write(execute_batch, batch)
                    executed += len(batch)

                    # Progress report
                    elapsed = time.time() - start_time
                    rate = (executed - start_from) / elapsed if elapsed > 0 else 0
                    remaining = (total - executed) / rate if rate > 0 else 0

                    print(
                        f"Progress: {executed}/{total} ({100*executed/total:.1f}%) | "
                        f"Rate: {rate:.1f} stmt/s | "
                        f"ETA: {remaining/60:.1f} min",
                        flush=True
                    )

                except Exception as e:
                    print(f"\nError at statement {executed}: {e}")
                    print(f"Statement: {batch[0][:100]}...")
                    print(f"\nTo resume, run with: --start-from {executed}")
                    raise

        total_time = time.time() - start_time
        print(f"\nCompleted! Total time: {total_time/60:.1f} minutes")
        print(f"Average rate: {(executed - start_from)/total_time:.1f} statements/second")

    finally:
        driver.close()


def main():
    parser = argparse.ArgumentParser(
        description="Execute Cypher statements from a file against Neo4j"
    )
    parser.add_argument("cypher_file", help="Path to the .cypher file")
    parser.add_argument(
        "--uri",
        default=_DEFAULT_URI,
        help=f"Neo4j URI (default from env: {_DEFAULT_URI})"
    )
    parser.add_argument(
        "--user",
        default=_DEFAULT_USER,
        help=f"Neo4j username (default from env: {_DEFAULT_USER})"
    )
    parser.add_argument(
        "--password",
        default=_DEFAULT_PASSWORD,
        help="Neo4j password (default from env / .env)"
    )
    parser.add_argument(
        "--database",
        default=_DEFAULT_DATABASE,
        help=f"Neo4j database name (default from env: {_DEFAULT_DATABASE})"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Number of statements per transaction (default: 1000)"
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=0,
        help="Start from this statement number (for resuming)"
    )

    args = parser.parse_args()

    if not Path(args.cypher_file).exists():
        print(f"Error: File not found: {args.cypher_file}")
        sys.exit(1)

    run_cypher_file(
        uri=args.uri,
        user=args.user,
        password=args.password,
        cypher_file=args.cypher_file,
        batch_size=args.batch_size,
        start_from=args.start_from,
        database=args.database
    )


if __name__ == "__main__":
    main()

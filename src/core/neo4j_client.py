# src/core/neo4j_client.py
"""
One shared Neo4j driver for the whole process.

The Neo4j Python driver is thread-safe and built to be created once and kept
for the application's lifetime: it owns a connection pool, and opening a
driver costs a TCP + auth handshake. search_graph() used to build (and tear
down) a brand-new driver on EVERY retrieval request. Both the indexer and the
retriever now go through get_driver().
"""

import atexit
import logging
import threading

from src.core.config_loader import CONFIG

_driver = None
_lock = threading.Lock()


def get_driver():
    """The process-wide driver, created lazily. Creating it does not connect;
    the first session does, so an unreachable Neo4j surfaces there (and the
    callers already handle that)."""
    global _driver
    with _lock:
        if _driver is None:
            from neo4j import GraphDatabase  # imported lazily so unit tests can run without the driver

            uri = CONFIG.get("neo4j", "uri", fallback="bolt://localhost:7687")
            user = CONFIG.get("neo4j", "user", fallback="neo4j")
            pwd = CONFIG.get("neo4j", "password", fallback="password")
            _driver = GraphDatabase.driver(uri, auth=(user, pwd))
            atexit.register(close_driver)
            logging.info(f"🔗 Neo4j driver created for {uri}")
        return _driver


def close_driver():
    global _driver
    with _lock:
        if _driver is not None:
            try:
                _driver.close()
            except Exception as e:  # noqa: BLE001
                logging.warning(f"⚠️ Neo4j driver close failed: {e}")
            _driver = None

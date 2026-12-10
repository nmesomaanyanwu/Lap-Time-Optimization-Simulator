"""MongoDB client wrapper with connection pooling."""

from __future__ import annotations

import os

from pymongo import MongoClient
from pymongo.database import Database

_client: MongoClient | None = None


def get_client() -> MongoClient:
    """Return a shared MongoClient instance (lazy-initialised)."""
    global _client
    if _client is None:
        uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        _client = MongoClient(uri, maxPoolSize=50)
    return _client


def get_database() -> Database:
    """Return the lapopt database handle."""
    db_name = os.environ.get("MONGO_DB", "lapopt")
    return get_client()[db_name]


def close_client() -> None:
    """Gracefully close the MongoClient."""
    global _client
    if _client is not None:
        _client.close()
        _client = None

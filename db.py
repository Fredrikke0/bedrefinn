import itertools
import json
import os
import sqlite3
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from embedder import MATCH_THRESHOLD

load_dotenv()

DB_PATH = Path(os.getenv("BEDREFINN_DB_PATH", "bedrefinn.db"))


class SQLitePool:
    """Small connection factory with the subset of the old pool API we use."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")

    def wait(self, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        return None

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


pool = SQLitePool(DB_PATH)


def open_pool_or_raise() -> None:
    """Open the database and fail fast with a readable connectivity error."""
    try:
        pool.open()
        pool.wait()
    except (sqlite3.Error, OSError) as e:
        raise RuntimeError(
            "Database unavailable. Verify BEDREFINN_DB_PATH is correct and writable."
        ) from e


def _as_float32(value) -> np.ndarray:
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.array(value, dtype=np.float32, copy=True)


def _embedding_to_blob(embedding) -> bytes:
    return _as_float32(embedding).tobytes()


def _blob_to_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def get_all_listings():
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT id, title, price FROM listings ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def upsert_category(category_id: str, name: str) -> None:
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO categories (id, name) VALUES (?, ?) "
            "ON CONFLICT (id) DO UPDATE SET name = excluded.name",
            (category_id, name),
        )


def get_categories():
    with pool.connection() as conn:
        rows = conn.execute("SELECT id, name FROM categories ORDER BY name").fetchall()
        return [dict(row) for row in rows]


def get_random_image(category_ids: Sequence[str] | None = None, free_only: bool = False):
    parameters: list[object] = []
    filters = ["li.embedding IS NOT NULL"]
    if category_ids:
        placeholders = ",".join("?" for _ in category_ids)
        filters.append(f"l.category_id IN ({placeholders})")
        parameters.extend(category_ids)
    if free_only:
        filters.append("l.price = 0")
    with pool.connection() as conn:
        row = conn.execute(
            f"""
            SELECT li.id AS image_id, l.title, li.local_path, li.image_url
            FROM listings l
            JOIN listing_images li ON li.listing_id = l.id
            WHERE {' AND '.join(filters)}
            ORDER BY RANDOM()
            LIMIT 1
            """,
            parameters,
        ).fetchone()
        return dict(row) if row is not None else None


def get_image_embedding(image_id: int):
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT li.listing_id, li.embedding, l.url FROM listing_images li "
            "JOIN listings l ON l.id = li.listing_id "
            "WHERE li.id = ? AND li.embedding IS NOT NULL",
            (image_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "listing_id": row["listing_id"],
            "embedding": _blob_to_embedding(row["embedding"]),
            "url": row["url"],
        }


class _EmbeddingIndex:
    def __init__(
        self,
        embeddings: np.ndarray,
        image_ids: np.ndarray,
        listing_ids: np.ndarray,
        prices: np.ndarray,
        category_ids: np.ndarray,
    ):
        self.embeddings = embeddings
        self.image_ids = image_ids
        self.listing_ids = listing_ids
        self.prices = prices
        self.category_ids = category_ids


_index: _EmbeddingIndex | None = None
_index_key: tuple[str, int] | None = None


def reset_index() -> None:
    """Drop the cached vector index; the next search reloads it from SQLite."""
    global _index, _index_key
    _index = None
    _index_key = None


def _get_index() -> _EmbeddingIndex:
    global _index, _index_key
    key = (str(DB_PATH), id(pool))
    if _index is not None and _index_key == key:
        return _index
    with pool.connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM listing_images li "
            "JOIN listings l ON l.id = li.listing_id "
            "WHERE li.embedding IS NOT NULL"
        ).fetchone()[0]
        if count == 0:
            index = _EmbeddingIndex(
                np.empty((0, 0), dtype=np.float32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=object),
            )
        else:
            cursor = conn.execute(
                "SELECT li.id, li.listing_id, li.embedding, l.price, l.category_id "
                "FROM listing_images li "
                "JOIN listings l ON l.id = li.listing_id "
                "WHERE li.embedding IS NOT NULL"
            )
            first = cursor.fetchone()
            dimension = len(first["embedding"]) // 4
            embeddings = np.empty((count, dimension), dtype=np.float32)
            image_ids = np.empty(count, dtype=np.int64)
            listing_ids = np.empty(count, dtype=np.int64)
            prices = np.empty(count, dtype=np.int64)
            category_ids = np.empty(count, dtype=object)
            for position, row in enumerate(itertools.chain((first,), cursor)):
                blob = row["embedding"]
                if len(blob) != dimension * 4:
                    raise ValueError("Inconsistent embedding dimensions in database")
                embeddings[position] = np.frombuffer(blob, dtype=np.float32)
                image_ids[position] = row["id"]
                listing_ids[position] = row["listing_id"]
                prices[position] = row["price"] if row["price"] is not None else -1
                category_ids[position] = row["category_id"]
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings /= np.maximum(norms, 1e-12)
            index = _EmbeddingIndex(embeddings, image_ids, listing_ids, prices, category_ids)
    _index = index
    _index_key = key
    return index


def _fetch_image_metadata(image_ids: Sequence[int]) -> dict[int, dict]:
    if not image_ids:
        return {}
    placeholders = ",".join("?" for _ in image_ids)
    with pool.connection() as conn:
        rows = conn.execute(
            f"""
            SELECT li.id AS image_id, li.listing_id, li.image_url, li.local_path,
                   l.title, l.price, l.url, l.category_id, c.name AS category_name
            FROM listing_images li
            JOIN listings l ON l.id = li.listing_id
            LEFT JOIN categories c ON c.id = l.category_id
            WHERE li.id IN ({placeholders})
            """,
            list(image_ids),
        ).fetchall()
    return {row["image_id"]: dict(row) for row in rows}


def search_by_embedding(
    embedding: np.ndarray,
    limit: int = 10,
    free_only: bool = False,
    min_score: float = MATCH_THRESHOLD,
    exclude_listing_id: int | None = None,
    text_embedding: np.ndarray | None = None,
    category_ids: Sequence[str] | None = None,
):
    """Find visual matches, optionally reranking up to 300 listings by text."""
    if limit <= 0:
        return []
    index = _get_index()
    if index.image_ids.size == 0:
        return []

    query = _as_float32(embedding).reshape(-1)
    if query.shape[0] != index.embeddings.shape[1]:
        raise ValueError("Query embedding dimension does not match database")
    query /= max(float(np.linalg.norm(query)), 1e-12)
    scores = index.embeddings @ query

    mask = scores >= min_score
    if free_only:
        mask &= index.prices == 0
    if category_ids:
        wanted = set(category_ids)
        mask &= np.fromiter(
            (category in wanted for category in index.category_ids),
            dtype=bool,
            count=index.image_ids.size,
        )
    if exclude_listing_id is not None:
        mask &= index.listing_ids != exclude_listing_id
    if not mask.any():
        return []

    candidate_positions = np.flatnonzero(mask)
    order = candidate_positions[np.argsort(-scores[candidate_positions], kind="stable")]
    candidate_limit = 300 if text_embedding is not None else limit
    selected: list[int] = []
    seen_listings: set[int] = set()
    for position in order:
        listing_id = int(index.listing_ids[position])
        if listing_id in seen_listings:
            continue
        seen_listings.add(listing_id)
        selected.append(int(position))
        if len(selected) >= candidate_limit:
            break

    text_scores: list[float] | None = None
    if text_embedding is not None:
        text_query = _as_float32(text_embedding).reshape(-1)
        if text_query.shape[0] != index.embeddings.shape[1]:
            raise ValueError("Text embedding dimension does not match database")
        text_query /= max(float(np.linalg.norm(text_query)), 1e-12)
        raw_text_scores = index.embeddings[selected] @ text_query
        reranked = sorted(
            range(len(selected)),
            key=lambda i: (
                -float(raw_text_scores[i]),
                -float(scores[selected[i]]),
                int(index.listing_ids[selected[i]]),
            ),
        )
        selected = [selected[i] for i in reranked][:limit]
        text_scores = [float(raw_text_scores[i]) for i in reranked][:limit]

    image_ids = [int(index.image_ids[position]) for position in selected]
    metadata = _fetch_image_metadata(image_ids)
    results = []
    for result_index, (position, image_id) in enumerate(zip(selected, image_ids, strict=True)):
        row = metadata.get(image_id)
        if row is None:
            continue
        result = {
            "id": row["listing_id"],
            "image_id": image_id,
            "title": row["title"],
            "image_url": row["image_url"],
            "local_path": row["local_path"],
            "price": row["price"],
            "url": row["url"],
            "category_id": row["category_id"],
            "category_name": row["category_name"],
            "similarity": float(scores[position]),
        }
        if text_scores is not None:
            result["text_similarity"] = text_scores[result_index]
        results.append(result)
    return results


def upsert_listing_and_embedding_status(
    title: str,
    price: int | None,
    description: str | None = None,
    url: str | None = None,
    location: str | None = None,
    source_id: str | None = None,
    source_timestamp: int | None = None,
    category_id: str | None = None,
) -> tuple[int, bool, bool] | None:
    """Insert listing if new; always return (listing_id, inserted, has_embeddings)."""
    with pool.connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO listings (
                title, price, description, url, location, source_id, source_timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (source_id) DO NOTHING
            """,
            (title, price, description, url, location, source_id, source_timestamp),
        )
        inserted = cursor.rowcount > 0
        row = conn.execute(
            "SELECT l.id, EXISTS("
            "SELECT 1 FROM listing_images li "
            "WHERE li.listing_id = l.id AND li.embedding IS NOT NULL"
            ") AS has_embeddings FROM listings l WHERE l.source_id = ?",
            (source_id,),
        ).fetchone()
        if row is None:
            return None
        if category_id is not None:
            conn.execute(
                "UPDATE listings SET category_id = ? WHERE id = ?",
                (category_id, row["id"]),
            )
        return int(row["id"]), inserted, bool(row["has_embeddings"])


def delete_listing_images_for_listing(listing_id: int) -> int:
    with pool.connection() as conn:
        cursor = conn.execute(
            "DELETE FROM listing_images WHERE listing_id = ?", (listing_id,)
        )
        return cursor.rowcount


def insert_listing_images(
    rows: Sequence[tuple[int, str, str, np.ndarray]],
) -> int:
    """Insert multiple listing images in one transaction and return inserted row count."""
    if not rows:
        return 0
    with pool.connection() as conn:
        conn.executemany(
            "INSERT INTO listing_images (listing_id, image_url, local_path, embedding) "
            "VALUES (?, ?, ?, ?)",
            [
                (listing_id, image_url, local_path, _embedding_to_blob(embedding))
                for listing_id, image_url, local_path, embedding in rows
            ],
        )
    return len(rows)


def get_images_for_reembedding(conn) -> list[tuple[int, str | None]]:
    rows = conn.execute("SELECT id, local_path FROM listing_images ORDER BY id").fetchall()
    return [(row[0], row[1]) for row in rows]


def update_image_embeddings(
    conn,
    rows: Sequence[tuple[np.ndarray, int]],
) -> int:
    before = conn.total_changes
    conn.executemany(
        "UPDATE listing_images SET embedding = ? WHERE id = ?",
        [(_embedding_to_blob(embedding), image_id) for embedding, image_id in rows],
    )
    return conn.total_changes - before


def recreate_schema() -> None:
    """Drop and recreate tables from schema.sql."""
    schema_sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    with pool.connection() as conn:
        conn.executescript(
            "DROP TABLE IF EXISTS listing_images;"
            "DROP TABLE IF EXISTS listings;"
            "DROP TABLE IF EXISTS categories;"
        )
        conn.executescript(schema_sql)
    reset_index()


def ensure_schema() -> None:
    with pool.connection() as conn:
        conn.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


def mark_stale_listings_since_timestamp(
    seen_source_ids: Sequence[str],
    cutoff_source_timestamp: int,
    include_cutoff: bool = True,
    category_id: str | None = None,
) -> tuple[int, int]:
    """Mark unseen listings as stale for timestamps >= cutoff; revive seen listings.

    This supports partial full-scan runs: if the API is ordered newest->oldest and
    the scan has reached `cutoff_source_timestamp`, then any DB listing at or newer
    than that timestamp that was not seen can be treated as stale.

    If `include_cutoff` is False, only rows strictly newer than the cutoff are
    considered stale candidates (useful for interrupted scans).

    Returns (newly_stale_count, revived_count).
    """
    seen_json = json.dumps(list(seen_source_ids))
    cutoff_operator = ">=" if include_cutoff else ">"
    category_filter = " AND category_id = ?" if category_id is not None else ""
    category_parameters = (category_id,) if category_id is not None else ()
    with pool.connection() as conn:
        cursor = conn.execute(
            "UPDATE listings SET is_stale = 1, updated_at = CURRENT_TIMESTAMP "
            "WHERE is_stale = 0 "
            "AND source_timestamp IS NOT NULL "
            f"AND source_timestamp {cutoff_operator} ? "
            "AND source_id NOT IN (SELECT value FROM json_each(?))" + category_filter,
            (cutoff_source_timestamp, seen_json) + category_parameters,
        )
        newly_stale = cursor.rowcount or 0
        cursor = conn.execute(
            "UPDATE listings SET is_stale = 0, updated_at = CURRENT_TIMESTAMP "
            "WHERE is_stale = 1 "
            "AND source_id IN (SELECT value FROM json_each(?))" + category_filter,
            (seen_json,) + category_parameters,
        )
        revived = cursor.rowcount or 0
    return newly_stale, revived


def delete_stale_listings(category_id: str | None = None) -> tuple[int, list[str]]:
    """Delete stale listings and return (deleted_count, local_image_paths)."""
    category_filter = " AND l.category_id = ?" if category_id is not None else ""
    delete_category_filter = " AND category_id = ?" if category_id is not None else ""
    parameters = (category_id,) if category_id is not None else ()
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT li.local_path FROM listing_images li "
            "JOIN listings l ON l.id = li.listing_id "
            "WHERE l.is_stale = 1 AND li.local_path IS NOT NULL" + category_filter,
            parameters,
        ).fetchall()
        local_paths = [row[0] for row in rows]
        cursor = conn.execute(
            "DELETE FROM listings WHERE is_stale = 1" + delete_category_filter,
            parameters,
        )
        deleted = cursor.rowcount or 0
    return deleted, local_paths

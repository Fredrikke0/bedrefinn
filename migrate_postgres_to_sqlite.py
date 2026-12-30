"""One-time export from the old Postgres/pgvector database to SQLite."""

import os
import sqlite3
from pathlib import Path

import numpy as np
from dotenv import load_dotenv


def timestamp(value):
    return value.isoformat() if hasattr(value, "isoformat") else value


def embedding_blob(value):
    if value is None:
        return None
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value, dtype=np.float32).tobytes()


def main() -> None:
    load_dotenv()
    source_url = os.getenv("DATABASE_URL")
    if not source_url:
        raise SystemExit("Set DATABASE_URL to the old Postgres database.")
    target_path = Path(os.getenv("BEDREFINN_DB_PATH", "bedrefinn.db"))
    if target_path.exists():
        raise SystemExit(f"Refusing to overwrite existing SQLite database: {target_path}")

    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise SystemExit(
            "Install the optional Postgres dependencies first: "
            "uv run --extra postgres python migrate_postgres_to_sqlite.py"
        ) from error

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(source_url) as source, sqlite3.connect(target_path) as target:
        register_vector(source)
        target.executescript(
            Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        )

        categories = source.execute("SELECT id, name FROM categories").fetchall()
        target.executemany(
            "INSERT INTO categories (id, name) VALUES (?, ?)", categories
        )

        listings = source.execute(
            "SELECT id, title, price, description, url, location, source_id, "
            "source_timestamp, is_stale, created_at, updated_at, category_id "
            "FROM listings ORDER BY id"
        ).fetchall()
        target.executemany(
            "INSERT INTO listings (id, title, price, description, url, location, "
            "source_id, source_timestamp, is_stale, created_at, updated_at, category_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7],
                    int(bool(row[8])), timestamp(row[9]), timestamp(row[10]), row[11],
                )
                for row in listings
            ],
        )

        batch = []
        for image_id, listing_id, image_url, local_path, embedding in source.execute(
            "SELECT id, listing_id, image_url, local_path, embedding "
            "FROM listing_images ORDER BY id"
        ):
            blob = embedding_blob(embedding)
            batch.append((image_id, listing_id, image_url, local_path, blob))
            if len(batch) >= 1000:
                target.executemany(
                    "INSERT INTO listing_images (id, listing_id, image_url, local_path, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    batch,
                )
                batch.clear()
        if batch:
            target.executemany(
                "INSERT INTO listing_images (id, listing_id, image_url, local_path, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                batch,
            )
        target.commit()

    print(
        f"Migrated {len(listings)} listings and images to {target_path}. "
        "Existing Postgres database was not modified."
    )


if __name__ == "__main__":
    main()

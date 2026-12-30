CREATE TABLE IF NOT EXISTS categories (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    price INTEGER,
    description TEXT,
    url TEXT,
    location TEXT,
    source_id TEXT UNIQUE NOT NULL,
    source_timestamp INTEGER,
    is_stale INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    category_id TEXT REFERENCES categories(id)
);

CREATE INDEX IF NOT EXISTS listings_category_id_idx ON listings (category_id);

CREATE TABLE IF NOT EXISTS listing_images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    image_url TEXT NOT NULL,
    local_path TEXT,
    embedding BLOB
);

CREATE INDEX IF NOT EXISTS listing_images_listing_id_idx
ON listing_images (listing_id);

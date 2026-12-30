# BedreFINN

Search FINN furniture and interior listings in the Oslo area by text or similar
images.

## Setup

Requires Linux or macOS 15 or newer, mise, and uv.

### macOS

With Homebrew:

```sh
brew install mise uv
```

### Linux

Install mise and uv with your package manager or their installers. For example
on Debian/Ubuntu:

```sh
curl https://mise.run | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Project

From the project directory:

```sh
mise trust
mise setup
```

`mise setup` installs dependencies and creates the SQLite database at
`bedrefinn.db` (or `BEDREFINN_DB_PATH`), applying `schema.sql` without deleting
existing data.

## Run

Download listings; rerun this task whenever you want to refresh them:

```sh
mise run:download
```

Press Ctrl+C to stop and wait for pending images to finish processing. Then start
the API:

```sh
mise run:site
```

The API listens on http://127.0.0.1:8001. The frontend lives in
`billybaba-web/bedrefinn/`; serve that directory with nginx at `/bedrefinn/` and
proxy `/bedrefinn/api/` to the API. For local development, create
`billybaba-web/bedrefinn/config.js` containing
`window.BEDREFINN_API = "http://127.0.0.1:8001";` and serve the frontend with
any static server. Click a result image to find similar listings, and add text
to refine those matches.

Setup and normal downloads preserve existing data, except listings that disappear
from FINN search results are deleted along with their local images. `--clean-run`
deletes all listings and local images. After changing the model or backend,
re-embed saved images without re-scraping:

```sh
mise run:reembed
```

Embeddings are stored as SQLite `BLOB`s and searched in memory with NumPy. The
API loads the vector index on the first search, so the first query after startup
may take a moment.

Existing Postgres databases are not migrated automatically. Either re-run
ingestion with `--clean-run`, or export the old database once with
`migrate_postgres_to_sqlite.py` (requires the optional `postgres` extra):

```sh
uv run --extra postgres python migrate_postgres_to_sqlite.py
```

## Deploy to Hetzner

The API service only needs the app and the SQLite database file. The frontend
lives in `billybaba-web/bedrefinn/` and is served as a static site. Images are
served directly from the FINN image URL stored in the database, so there is no
image sync step.

On the server, install the app with `uv sync --torch-backend=cpu` and run it
behind a reverse proxy. The SigLIP2 model is downloaded from Hugging Face on
first start; pre-download it during setup if you want to avoid the startup
delay.

Minimal nginx routing (adjust the static root to match the existing
`billybaba-web` setup):

```nginx
location = /bedrefinn { return 301 /bedrefinn/; }
location /bedrefinn/ {
    root /srv/billybaba;
    try_files $uri $uri/ =404;
}
location /bedrefinn/api/ {
    proxy_pass http://127.0.0.1:8001/;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header X-Forwarded-Proto $scheme;
}
```

The frontend uses `window.BEDREFINN_API` if present, otherwise
`/bedrefinn/api`. A local `billybaba-web/bedrefinn/config.js` can override it
for development.

For example, a systemd unit named `bedrefinn`:

```ini
[Unit]
Description=BedreFINN
After=network.target

[Service]
WorkingDirectory=/srv/bedrefinn
EnvironmentFile=/srv/bedrefinn/.env
ExecStart=/srv/bedrefinn/.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8001
Restart=always

[Install]
WantedBy=multi-user.target
```

Upload the local database whenever you want to refresh the server:

```sh
HETZNER_HOST=root@your-server mise run deploy:db
```

`deploy:db` makes a consistent snapshot of the local SQLite database, stops the
`bedrefinn` systemd service on the server, copies the snapshot to
`/srv/bedrefinn/bedrefinn.db`, and starts the service again. Override
`HETZNER_SERVICE`, `HETZNER_DB_PATH`, or `HETZNER_DB_OWNER` if your server uses
different names or needs the file owned by a service user.

To refresh the server after re-embedding:

```sh
mise run:reembed
HETZNER_HOST=root@your-server mise run deploy:db
```

The API returns FINN image URLs directly. If you later want the server to serve
images from its own disk, add an nginx `/images` route and change the API to
return local paths.

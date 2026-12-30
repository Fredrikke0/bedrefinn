# BedreFINN

Search FINN furniture and interior listings in the Oslo area by text or similar
images.

## Setup

Requires Linux or macOS 15 or newer, mise, uv, and a running Podman or Docker
engine.

### macOS

With Homebrew:

```sh
brew install mise uv podman
podman machine init   # once for a new machine
podman machine start
```

Or start Docker Desktop.

### Linux

Install mise, uv, and Podman (or Docker) with your package manager. For example
on Debian/Ubuntu:

```sh
sudo apt install podman
curl https://mise.run | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Rootless Podman runs without a daemon. If you use Docker, start the Docker
service.

### Project

From the project directory:

```sh
mise trust
mise setup
```

`mise setup` installs dependencies, starts the `bedrefinn-db` Postgres container
(or starts it if it already exists), and applies `schema.sql` without deleting
data.


## Run

Download listings; rerun this task whenever you want to refresh them:

```sh
mise run:download
```

Press Ctrl+C to stop and wait for pending images to finish processing. Then start
the site (this also starts the Postgres container if it is not running):

```sh
mise run:site
```

Open http://127.0.0.1:8001. Click a result image to find similar listings, and add
text to refine those matches.

Setup and normal downloads preserve existing data, except listings that disappear
from FINN search results are deleted along with their local images. `--clean-run`
deletes all listings and local images. After changing the model or backend,
re-embed saved images without re-scraping:

```sh
mise run:reembed
```

Existing databases are migrated by `mise setup` (the embedding column becomes
untyped `vector` and the old HNSW index is dropped); run `mise run:reembed`
after upgrading from the old schema or model.

## Deploy to Hetzner

The server only needs the database and the app. Images are served from the
local `images/` directory when present, and otherwise fall back to the FINN
image URL stored in the database, so there is no image sync step.

On the server, run Postgres with pgvector (for example the same
`pgvector/pgvector:pg18-trixie` container as local development), install the
app with `uv sync --torch-backend=cpu`, and run it behind a reverse proxy. The
SigLIP2 model is downloaded from Hugging Face on first start; pre-download it
during setup if you want to avoid the startup delay.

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

`deploy:db` stops the `bedrefinn` systemd service on the server, drops and
recreates the database, streams a `pg_dump` into `pg_restore`, and starts the
service again. Override
`HETZNER_SERVICE`, `HETZNER_DB_CONTAINER`, `HETZNER_DB_NAME`, or
`HETZNER_DB_USER` if your server uses different names. Local container and
database names can be overridden with `LOCAL_DB_CONTAINER`, `LOCAL_DB_NAME`,
and `LOCAL_DB_USER`.

To refresh the server after re-embedding:

```sh
mise run:reembed
HETZNER_HOST=root@your-server mise run deploy:db
```

If you later want the server to serve images from its own disk, copy the
`images/` directory to the server; the app will use local files automatically
when they exist.

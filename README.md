# BedreFINN

Search FINN furniture and interior listings in the Oslo area by text or similar
images. Kitchenware, tableware, and decorations are excluded.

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

### Models

On macOS, Core ML is used automatically when converted models are present.
Convert them once:

```sh
uv run python convert_coreml.py --batch-size 1
uv run python convert_coreml.py --batch-size 32
uv run python convert_coreml.py --text
```

On Linux, the PyTorch backend is used automatically; no conversion is needed.
On macOS without converted models, the PyTorch backend is used as a fallback.
Force a backend with `BEDREFIN_BACKEND=coreml` or `BEDREFIN_BACKEND=torch`.

## Run

Download listings; rerun this task whenever you want to refresh them:

```sh
mise run:download
```

Press Ctrl+C to stop and wait for pending images to finish processing. Then start
the site:

```sh
mise run:site
```

Open http://127.0.0.1:8001. Click a result image to find similar listings, and add
text to refine those matches.

Setup and normal downloads preserve existing data. `--clean-run` deletes all
listings and local images. After changing the model or backend, re-embed saved
images without re-scraping:

```sh
mise run:reembed
```

Existing databases are migrated by `mise setup` (the embedding column becomes
untyped `vector` and the old HNSW index is dropped); run `mise run:reembed`
after upgrading from the old schema or model.

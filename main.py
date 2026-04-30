from fastapi import FastAPI, BackgroundTasks
from contextlib import asynccontextmanager
from threading import Lock
import numpy as np
import db
import embedder
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# ---------------------------------------------------------------------------
# UMAP point-cloud cache
# ---------------------------------------------------------------------------
# Populated lazily on first call to /pointcloud or invalidated via
# /pointcloud/refresh.  Keyed by listing id so the search overlay can find
# each point quickly.
# ---------------------------------------------------------------------------
_pc_lock = Lock()
_pc_cache: dict | None = None   # {"points": [...], "id_to_idx": {...}}


def _build_pointcloud() -> dict:
    """Fetch all embeddings, UMAP→3D, return serialisable dict."""
    import umap  # lazy import – only needed here

    rows = db.get_all_embeddings_with_metadata()
    if not rows:
        return {"points": [], "id_to_idx": {}}

    matrix = np.array([r["embedding"] for r in rows], dtype=np.float32)

    n = len(matrix)
    n_neighbors = min(15, n - 1)
    reducer = umap.UMAP(n_components=3, n_neighbors=n_neighbors,
                        metric="cosine", random_state=42)
    coords = reducer.fit_transform(matrix).tolist()

    points = []
    id_to_idx: dict[int, int] = {}
    for i, row in enumerate(rows):
        lid = row["id"]
        local_path = row.get("local_path")
        image_src = (
            f"/{local_path.lstrip('/')}" if local_path else row.get("image_url")
        )
        id_to_idx[lid] = i
        points.append(
            {
                "id": lid,
                "title": row["title"],
                "price": row["price"],
                "url": row["url"],
                "image_src": image_src,
                "x": coords[i][0],
                "y": coords[i][1],
                "z": coords[i][2],
                # similarity populated by /search overlay; default None
                "similarity": None,
                "match_pct": None,
            }
        )

    return {"points": points, "id_to_idx": id_to_idx}


def _get_pointcloud() -> dict:
    global _pc_cache
    with _pc_lock:
        if _pc_cache is None:
            _pc_cache = _build_pointcloud()
        return _pc_cache


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    db.pool.open()
    db.pool.wait()
    yield
    db.pool.close()

app = FastAPI(lifespan=lifespan)
app.mount("/images", StaticFiles(directory="images"), name="images")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def read_root():
    return FileResponse("static/index.html")


@app.get("/sky")
def sky():
    return FileResponse("static/pointcloud.html")


@app.get("/pointcloud")
def get_pointcloud():
    """Return UMAP-reduced 3-D coordinates for every embedded listing."""
    pc = _get_pointcloud()
    return {"points": pc["points"]}


@app.post("/pointcloud/refresh")
def refresh_pointcloud(background_tasks: BackgroundTasks):
    """Invalidate the cache and rebuild in the background."""
    global _pc_cache
    with _pc_lock:
        _pc_cache = None
    background_tasks.add_task(_get_pointcloud)
    return {"status": "rebuilding"}


@app.get("/search/")
def search(
    query: str,
    limit: int = 60,
    free_only: bool = False,
    min_match_pct: float = 75.0,
):
    query_emb = embedder.embed_text(f"a photo of a {query}")
    min_prob = min(max(min_match_pct / 100.0, 0.0), 0.99)
    min_score = embedder.prob_to_cosine(min_prob)
    results = db.search_by_embedding(
        query_emb,
        limit=limit,
        free_only=free_only,
        min_score=min_score,
    )

    # Build a similarity lookup for the point-cloud overlay
    sim_by_id: dict[int, tuple[float, int]] = {}
    formatted_results = []
    for row in results:
        local_path = row.get("local_path")
        image_src = f"/{local_path.lstrip('/')}" if local_path else row.get("image_url")
        sim = float(row.get("similarity") or 0.0)
        match_pct = round(embedder.cosine_to_prob(sim) * 100)
        lid = int(row.get("id"))
        sim_by_id[lid] = (sim, match_pct)
        formatted_results.append(
            {
                "id": lid,
                "title": row.get("title"),
                "image_src": image_src,
                "url": row.get("url"),
                "similarity": sim,
                "match_pct": match_pct,
            }
        )

    # Annotate cached point-cloud points with similarity scores (read-only copy)
    pc = _get_pointcloud()
    annotated_points = []
    id_to_idx = pc["id_to_idx"]
    base_points = pc["points"]
    for pt in base_points:
        lid = pt["id"]
        if lid in sim_by_id:
            sim, match_pct = sim_by_id[lid]
            annotated_points.append({**pt, "similarity": sim, "match_pct": match_pct})
        else:
            annotated_points.append({**pt, "similarity": None, "match_pct": None})

    return {
        "results": formatted_results,
        "pointcloud": annotated_points,
    }


@app.get("/listings")
def get_listings():
    listings = db.get_all_listings()
    return {"listings": listings}
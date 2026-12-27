import os
import sys
from pathlib import Path

DEFAULT_MODEL_ID = "google/siglip2-base-patch32-256"


def _model_directory_name(model_id: str) -> str:
    return (
        "coreml" if model_id == "google/siglip2-base-patch16-256"
        else f"coreml_{model_id.rsplit('/', 1)[-1].removeprefix('siglip2-')}"
    )


def _default_model_dir(model_id: str) -> Path:
    return Path(os.getenv(
        "BEDREFIN_COREML_DIR",
        str(Path(__file__).resolve().parent / "benchmark_data" / _model_directory_name(model_id)),
    ))


def _coreml_models_available(model_id: str) -> bool:
    model_dir = _default_model_dir(model_id)
    return all(
        (model_dir / filename).exists()
        for filename in ("vision_1.mlpackage", "vision_32.mlpackage", "text_1.mlpackage")
    )


def _select_backend() -> str:
    requested = os.getenv("BEDREFIN_BACKEND", "auto").strip().lower()
    if requested in ("coreml", "torch"):
        return requested
    if requested not in ("", "auto"):
        raise ValueError("BEDREFIN_BACKEND must be 'auto', 'coreml', or 'torch'")
    if sys.platform == "darwin":
        try:
            import coremltools  # noqa: F401
        except ImportError:
            pass
        else:
            model_id = os.getenv("BEDREFIN_MODEL_ID", DEFAULT_MODEL_ID)
            if _coreml_models_available(model_id):
                return "coreml"
    return "torch"


BACKEND = _select_backend()

if BACKEND == "coreml":
    from embedder_coreml import (
        EMBEDDING_DIM,
        INFERENCE_DTYPE,
        MATCH_THRESHOLD,
        PREPROCESS_WORKERS,
        PreparedImageBatch,
        _load_model,
        _normalize,
        compute_units,
        cosine_to_prob,
        device,
        embed_images,
        embed_prepared_images,
        embed_text,
        iter_prepared_image_batches,
        model_dir,
        model_id,
        prob_to_cosine,
        submit_image_paths,
    )
else:
    from embedder_torch import (
        EMBEDDING_DIM,
        INFERENCE_DTYPE,
        MATCH_THRESHOLD,
        PREPROCESS_WORKERS,
        PreparedImageBatch,
        _load_model,
        _normalize,
        compute_units,
        cosine_to_prob,
        device,
        embed_images,
        embed_prepared_images,
        embed_text,
        iter_prepared_image_batches,
        model_dir,
        model_id,
        prob_to_cosine,
        submit_image_paths,
    )

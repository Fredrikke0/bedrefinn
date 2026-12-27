import math
import os
from pathlib import Path

import coremltools as ct
import numpy as np
from dotenv import load_dotenv

import image_preprocessing

load_dotenv()

BACKEND = "coreml"
model_id = os.getenv("BEDREFIN_MODEL_ID", "google/siglip2-base-patch32-256")
device = "coreml"
INFERENCE_DTYPE = "float16"
compute_units = os.getenv("BEDREFIN_COREML_COMPUTE_UNITS", "ALL")
model_directory_name = (
    "coreml" if model_id == "google/siglip2-base-patch16-256"
    else f"coreml_{model_id.rsplit('/', 1)[-1].removeprefix('siglip2-')}"
)
model_dir = Path(os.getenv(
    "BEDREFIN_COREML_DIR",
    str(Path(__file__).resolve().parent / "benchmark_data" / model_directory_name),
))
PREPROCESS_WORKERS = int(os.getenv("BEDREFIN_PREPROCESS_WORKERS", "4"))


def _load_model(filename: str):
    model = ct.models.MLModel(str(model_dir / filename), compute_units=ct.ComputeUnit[compute_units])
    if model.user_defined_metadata.get("model_id") != model_id:
        raise ValueError(f"Core ML model does not match {model_id}: {filename}")
    return model


image_models = {size: _load_model(f"vision_{size}.mlpackage") for size in (1, 32)}
text_model = _load_model("text_1.mlpackage")
processor = image_preprocessing.load_processor(model_id)
TEXT_SEQUENCE_LENGTH = int(text_model.get_spec().description.input[0].type.multiArrayType.shape[1])
EMBEDDING_DIM = int(text_model.user_defined_metadata["embedding_dim"])
_logit_scale = float(text_model.user_defined_metadata["logit_scale"])
_logit_bias = float(text_model.user_defined_metadata["logit_bias"])

# Cosine similarity where sigmoid(logit_scale * sim + logit_bias) = 0.5.
MATCH_THRESHOLD = -_logit_bias / _logit_scale


def cosine_to_prob(cosine_sim: float) -> float:
    """Convert raw cosine similarity to calibrated match probability."""
    logit = _logit_scale * cosine_sim + _logit_bias
    return 1.0 / (1.0 + math.exp(-logit))


def prob_to_cosine(prob: float) -> float:
    """Convert target probability (0..1) to a cosine threshold."""
    clipped_prob = min(max(prob, 1e-6), 1.0 - 1e-6)
    logit = math.log(clipped_prob / (1.0 - clipped_prob))
    return (logit - _logit_bias) / _logit_scale


def _normalize(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def embed_text(text: str) -> np.ndarray:
    inputs = processor(
        text=[text], padding="max_length", truncation=True,
        max_length=TEXT_SEQUENCE_LENGTH, return_tensors="np",
    )
    embeddings = text_model.predict({"input_ids": inputs["input_ids"].astype(np.int32)})["embeddings"]
    return _normalize(embeddings)[0]


def embed_prepared_images(pixel_values: np.ndarray) -> np.ndarray:
    if not len(pixel_values):
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    outputs = []
    for start in range(0, len(pixel_values), 32):
        batch = np.ascontiguousarray(pixel_values[start:start + 32], dtype=np.float32)
        count = len(batch)
        if count <= 8:
            for image_index in range(count):
                outputs.append(image_models[1].predict({
                    "pixel_values": batch[image_index:image_index + 1],
                })["embeddings"])
        else:
            if count < 32:
                batch = np.pad(batch, ((0, 32 - count), (0, 0), (0, 0), (0, 0)))
            outputs.append(image_models[32].predict({"pixel_values": batch})["embeddings"][:count])
    return _normalize(np.concatenate(outputs))


PreparedImageBatch = image_preprocessing.PreparedImageBatch


def submit_image_paths(paths, skip_blank: bool = False):
    return image_preprocessing.submit_image_paths(
        paths, model_id, PREPROCESS_WORKERS, skip_blank=skip_blank,
    )


def iter_prepared_image_batches(paths, batch_size: int = 32, prefetch: bool = True):
    return image_preprocessing.iter_prepared_image_batches(
        paths, model_id, processor, batch_size=batch_size,
        prefetch=prefetch, preprocess_workers=PREPROCESS_WORKERS,
    )


def embed_images(images, batch_size: int = 32) -> np.ndarray:
    """Embed a list of images in batches. Returns an (N, D) array of L2-normalised embeddings."""
    if not images:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    all_embeddings = []
    for start in range(0, len(images), batch_size):
        batch_images = images[start : start + batch_size]
        pixel_values = processor(images=batch_images, return_tensors="np")["pixel_values"]
        all_embeddings.append(embed_prepared_images(pixel_values))

    return np.concatenate(all_embeddings, axis=0)

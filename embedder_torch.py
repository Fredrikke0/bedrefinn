import math
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from transformers import AutoModel

import image_preprocessing

load_dotenv()

BACKEND = "torch"
model_id = os.getenv("BEDREFIN_MODEL_ID", "google/siglip2-base-patch32-256")
model_directory_name = (
    "coreml" if model_id == "google/siglip2-base-patch16-256"
    else f"coreml_{model_id.rsplit('/', 1)[-1].removeprefix('siglip2-')}"
)
model_dir = Path(os.getenv(
    "BEDREFIN_COREML_DIR",
    str(Path(__file__).resolve().parent / "benchmark_data" / model_directory_name),
))
PREPROCESS_WORKERS = int(os.getenv("BEDREFIN_PREPROCESS_WORKERS", "4"))
compute_units = None

_requested_device = os.getenv("BEDREFIN_TORCH_DEVICE")
if _requested_device:
    device = _requested_device
elif torch.cuda.is_available():
    device = "cuda"
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

model = AutoModel.from_pretrained(model_id)
processor = image_preprocessing.load_processor(model_id)
model.eval()
model = model.to(device)

autocast_dtype: torch.dtype | None = None
if device == "cuda":
    if torch.cuda.is_bf16_supported():
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = torch.float16
if autocast_dtype is not None:
    model = model.to(autocast_dtype)
INFERENCE_DTYPE = (
    str(autocast_dtype).removeprefix("torch.") if autocast_dtype is not None else "float32"
)

if os.getenv("BEDREFIN_TORCH_COMPILE", "0") == "1":
    model = torch.compile(model, dynamic=True)

EMBEDDING_DIM = int(model.config.text_config.hidden_size)
TEXT_SEQUENCE_LENGTH = int(model.config.text_config.max_position_embeddings)

with torch.no_grad():
    _logit_scale = model.logit_scale.exp().item()
    _logit_bias = model.logit_bias.item()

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


def _autocast_context():
    if device == "cuda" and autocast_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=autocast_dtype)
    return nullcontext()


def _to_embedding_tensor(outputs: object) -> torch.Tensor:
    """SigLIP get_*_features may return a Tensor or a HF output object."""
    if isinstance(outputs, torch.Tensor):
        return outputs
    pooler = getattr(outputs, "pooler_output", None)
    if pooler is not None:
        return pooler
    last = getattr(outputs, "last_hidden_state", None)
    if last is not None:
        return last[:, 0, :]
    raise TypeError(f"Unsupported model output type: {type(outputs)!r}")


def embed_text(text: str) -> np.ndarray:
    inputs = processor(
        text=[text], padding="max_length", truncation=True,
        max_length=TEXT_SEQUENCE_LENGTH, return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad(), _autocast_context():
        embedding = _to_embedding_tensor(model.get_text_features(**inputs))
    embedding = F.normalize(embedding, p=2, dim=-1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def embed_prepared_images(pixel_values: np.ndarray) -> np.ndarray:
    if not len(pixel_values):
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(pixel_values, dtype=np.float32)).to(device)
    with torch.no_grad(), _autocast_context():
        embeddings = _to_embedding_tensor(model.get_image_features(pixel_values=tensor))
    embeddings = F.normalize(embeddings, p=2, dim=-1)
    return embeddings.cpu().numpy().astype(np.float32)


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


def _load_model(filename: str):
    raise NotImplementedError(
        "Core ML models are only available with the Core ML backend "
        "(set BEDREFIN_BACKEND=coreml on macOS)."
    )

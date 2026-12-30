import atexit
import multiprocessing
import os
import signal
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from pathlib import Path
from queue import Empty
from time import perf_counter
from typing import NamedTuple

import numpy as np
from PIL import Image
from transformers import AutoTokenizer, PreTrainedConfig, SiglipImageProcessorPil, SiglipProcessor

_processor = None
_ready = None
_preprocessor_pool = None
_preprocessor_ready = None
_preprocessor_batch_ids = count()


class PreparedImageBatch(NamedTuple):
    pixel_values: np.ndarray
    decode_seconds: float
    preprocess_seconds: float


def load_processor(model_id: str, local_files_only: bool = False):
    image_processor = SiglipImageProcessorPil.from_pretrained(
        model_id, local_files_only=local_files_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, config=PreTrainedConfig(), local_files_only=local_files_only,
    )
    config, kwargs = SiglipProcessor.get_processor_dict(
        model_id, local_files_only=local_files_only,
    )
    return SiglipProcessor.from_dict(
        config, image_processor=image_processor, tokenizer=tokenizer, **kwargs,
    )


def initialize_worker(ready, model_id: str):
    global _ready, _processor
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _ready = ready
    _processor = load_processor(model_id, local_files_only=True)
    _ready.put(None)


def prepare_paths(
    paths: list[str | Path], model_id: str, batch_id: int | None = None,
    skip_blank: bool = False, *, processor=None,
):
    global _processor
    if _ready is not None:
        _ready.put(batch_id)
    if processor is None:
        if _processor is None:
            _processor = load_processor(model_id, local_files_only=True)
        processor = _processor
    images = []
    kept_indices = []
    blank_indices = []
    decode_errors = []
    started = perf_counter()
    try:
        for index, path in enumerate(paths):
            try:
                with Image.open(path) as image:
                    converted = image.convert("RGB")
            except (OSError, ValueError) as error:
                if not skip_blank:
                    raise
                decode_errors.append(f"Error decoding image {path}: {error}")
                continue
            if skip_blank:
                with converted.convert("L") as grayscale:
                    blank = float(np.array(grayscale).std()) < 8.0
                if blank:
                    converted.close()
                    blank_indices.append(index)
                    continue
            images.append(converted)
            kept_indices.append(index)
        decode_seconds = perf_counter() - started
        started = perf_counter()
        pixel_values = (
            processor(images=images, return_tensors="np")["pixel_values"]
            if images else np.empty((0,), dtype=np.float32)
        )
        if skip_blank:
            return (
                pixel_values, decode_seconds, perf_counter() - started,
                kept_indices, blank_indices, decode_errors,
            )
        return pixel_values, decode_seconds, perf_counter() - started
    finally:
        for image in images:
            image.close()


def submit_image_paths(
    paths: list[str | Path],
    model_id: str,
    preprocess_workers: int,
    skip_blank: bool = False,
):
    global _preprocessor_pool, _preprocessor_ready
    if preprocess_workers < 1:
        raise ValueError("BEDREFIN_PREPROCESS_WORKERS must be at least 1")
    if _preprocessor_pool is None:
        context = multiprocessing.get_context("spawn")
        _preprocessor_ready = context.Queue()
        _preprocessor_pool = ProcessPoolExecutor(
            max_workers=preprocess_workers, mp_context=context,
            initializer=initialize_worker, initargs=(_preprocessor_ready, model_id),
        )
        atexit.register(_preprocessor_ready.close)
        atexit.register(_preprocessor_pool.shutdown)
        startup = [_preprocessor_pool.submit(os.getpid) for _ in range(preprocess_workers)]
        for _ in startup:
            try:
                _preprocessor_ready.get(timeout=30)
            except Empty as error:
                raise RuntimeError("Image preprocessing worker did not initialize") from error
        for future in startup:
            future.result()
    batch_id = next(_preprocessor_batch_ids)
    future = _preprocessor_pool.submit(
        prepare_paths, paths, model_id, batch_id, skip_blank,
    )
    try:
        while _preprocessor_ready.get(timeout=30) != batch_id:
            pass
    except Empty as error:
        future.cancel()
        raise RuntimeError("Image preprocessing worker did not start") from error
    return future


def iter_prepared_image_batches(
    paths: list[str | Path],
    model_id: str,
    processor,
    batch_size: int = 32,
    prefetch: bool = True,
    preprocess_workers: int = 4,
) -> Iterator[PreparedImageBatch]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not paths:
        return
    if not prefetch:
        for start in range(0, len(paths), batch_size):
            yield PreparedImageBatch(*prepare_paths(
                paths[start:start + batch_size], model_id, processor=processor,
            ))
        return
    pending = deque()

    def submit_batch(start: int) -> None:
        pending.append(submit_image_paths(
            paths[start:start + batch_size], model_id, preprocess_workers,
        ))

    try:
        next_start = 0
        for _ in range(preprocess_workers):
            if next_start >= len(paths):
                break
            submit_batch(next_start)
            next_start += batch_size
        for start in range(0, len(paths), batch_size):
            prepared = PreparedImageBatch(*pending.popleft().result())
            if next_start < len(paths):
                submit_batch(next_start)
                next_start += batch_size
            yield prepared
    finally:
        for future in pending:
            future.cancel()

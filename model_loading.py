import transformers.configuration_utils as configuration_utils
from transformers import AutoModel

# transformers 5.19's strict config validation calls repr() on the nested text
# config while checking union types. That instantiates a default SiglipConfig
# (vocab_size=32000) and logs a spurious bos/eos token warning even though the
# loaded config has vocab_size=256000. Suppress only those two messages.
_SUPPRESSED_WARNING_PREFIXES = (
    "Model config: bos_token_id",
    "Model config: eos_token_id",
)


def load_model(model_id: str, **kwargs):
    logger = configuration_utils.logger
    original_warning_once = logger.warning_once

    def filtered_warning_once(message, *args, **kwargs):
        if isinstance(message, str) and message.startswith(_SUPPRESSED_WARNING_PREFIXES):
            return
        return original_warning_once(message, *args, **kwargs)

    logger.warning_once = filtered_warning_once
    try:
        return AutoModel.from_pretrained(model_id, **kwargs)
    finally:
        logger.warning_once = original_warning_once

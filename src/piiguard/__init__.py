"""piiguard — двуязычный (RU/EN) детектор и токенизатор персональных данных.

Русские ФИО распознаются морфологически (pymorphy3), английские имена — через
spaCy; форматные типы (email, телефон, карты, СНИЛС, ИНН и т.д.) — regex.
"""

from __future__ import annotations

from .detect import (
    DetectorConfig,
    detect,
    detect_with_config,
    merge_adjacent_names,
    presets,
    to_gold_comparable,
)
from .corpus import build_parallel_corpus, mask_with_detector, mask_with_gold
from .tokenizer import (
    detokenize_obj,
    detokenize_text,
    mask_entities,
    tokenize_messages,
    tokenize_obj,
    tokenize_text,
)
from .types import DetectedEntity, Doc, GoldSpan, Lang

__all__ = [
    "Lang",
    "DetectedEntity",
    "GoldSpan",
    "detect",
    "detect_with_config",
    "DetectorConfig",
    "merge_adjacent_names",
    "to_gold_comparable",
    "presets",
    "tokenize_text",
    "detokenize_text",
    "tokenize_obj",
    "detokenize_obj",
    "tokenize_messages",
    "mask_entities",
    "Doc",
    "build_parallel_corpus",
    "mask_with_gold",
    "mask_with_detector",
]

__version__ = "0.1.0"

"""Распознавание русских имён: морфология (pymorphy3) + опциональный spaCy.

Морфологический детектор ПЕРЕИСПОЛЬЗУЕТ функции из patterns.py
(`_WORD_RE`, `_resolve_standalone_name`, `_has_overlap`,
`_has_blocking_name_context`) — это та же логика, что и в
`replace_morph_name_fields`, но вместо замены текста она возвращает спаны.
"""

from __future__ import annotations

from .patterns import (
    _WORD_RE,
    _has_blocking_name_context,
    _has_overlap,
    _resolve_standalone_name,
)

# (start, end, raw, label) — label это префикс токена ("ИМЯ_") или метка spaCy.
NameSpan = tuple[int, int, str, str]


def collect_morph_name_spans(text: str) -> list[NameSpan]:
    """Найти standalone-компоненты ФИО через pymorphy3 и вернуть их спаны.

    Каждый спан помечается префиксом ФАМИЛИЯ_/ИМЯ_/ОТЧЕСТВО_. Имена находятся
    по самим словам (без опоры на метки «фамилия»/«имя»), с тем же блок-листом
    контекста, что и в исходном `replace_morph_name_fields`.
    """
    words = list(_WORD_RE.finditer(text))
    spans: list[NameSpan] = []
    # _has_overlap ожидает список (start, end, str); используем prefix как str.
    seen: list[tuple[int, int, str]] = []

    for idx, word_match in enumerate(words):
        start, end = word_match.span()
        if _has_overlap(start, end, seen):
            continue
        if _has_blocking_name_context(idx, words):
            continue
        resolved = _resolve_standalone_name(word_match.group(0))
        if not resolved:
            continue
        prefix, _mask = resolved
        spans.append((start, end, word_match.group(0), prefix))
        seen.append((start, end, prefix))

    return spans


# --- Опциональный baseline на spaCy ru_core_news_sm (для сравнения) ---
_RU_NLP = None


def _get_ru_nlp():
    """Лениво загрузить и закэшировать модель ru_core_news_sm."""
    global _RU_NLP
    if _RU_NLP is None:
        import spacy

        # Для NER достаточно tok2vec+ner; парсер/лемматизатор отключаем ради скорости.
        _RU_NLP = spacy.load(
            "ru_core_news_sm",
            disable=["parser", "lemmatizer", "morphologizer", "attribute_ruler"],
        )
    return _RU_NLP


_RU_LABELS = ("PER", "LOC", "ORG")


def _doc_spans(doc) -> list[NameSpan]:
    return [
        (ent.start_char, ent.end_char, ent.text, ent.label_)
        for ent in doc.ents
        if ent.label_ in _RU_LABELS
    ]


def collect_spacy_ru_spans(text: str) -> list[NameSpan]:
    """Вернуть спаны сущностей spaCy ru_core_news_sm (PER/LOC/ORG).

    Метки не нормализуются здесь — этим занимается detect() через mapping.
    """
    return _doc_spans(_get_ru_nlp()(text))


def collect_spacy_ru_spans_batch(
    texts: list[str], batch_size: int = 64
) -> list[list[NameSpan]]:
    """Батч-обработка через nlp.pipe."""
    nlp = _get_ru_nlp()
    return [_doc_spans(doc) for doc in nlp.pipe(texts, batch_size=batch_size)]

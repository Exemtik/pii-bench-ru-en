"""Распознавание английских имён через spaCy en_core_web_sm.

Модель помечает имена как PERSON, но на синтетических данных иногда относит их
к ORG/GPE. Поэтому возвращаем PERSON/ORG/GPE, а решение, считать ли ORG/GPE
именем, принимает detect()/mapping (флаг aggressive_names).
"""

from __future__ import annotations

# (start, end, raw, spacy_label)
NameSpan = tuple[int, int, str, str]

_EN_NLP = None


def _get_en_nlp():
    """Лениво загрузить и закэшировать модель en_core_web_sm."""
    global _EN_NLP
    if _EN_NLP is None:
        import spacy

        _EN_NLP = spacy.load(
            "en_core_web_sm",
            disable=["parser", "lemmatizer", "tagger", "attribute_ruler"],
        )
    return _EN_NLP


_EN_LABELS = ("PERSON", "ORG", "GPE")


def _doc_spans(doc) -> list[NameSpan]:
    return [
        (ent.start_char, ent.end_char, ent.text, ent.label_)
        for ent in doc.ents
        if ent.label_ in _EN_LABELS
    ]


def collect_spacy_en_spans(text: str) -> list[NameSpan]:
    """Вернуть спаны сущностей spaCy (PERSON/ORG/GPE) для английского текста."""
    return _doc_spans(_get_en_nlp()(text))


def collect_spacy_en_spans_batch(
    texts: list[str], batch_size: int = 64
) -> list[list[NameSpan]]:
    """Батч-обработка через nlp.pipe (значительно быстрее на больших корпусах)."""
    nlp = _get_en_nlp()
    return [_doc_spans(doc) for doc in nlp.pipe(texts, batch_size=batch_size)]

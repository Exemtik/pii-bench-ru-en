"""Единое ядро обнаружения PII: regex + морфология (RU) + spaCy (RU/EN).

`detect()` возвращает список DetectedEntity (символьные спаны). На нём построены
и токенизатор (`tokenizer.tokenize_text`), и оценка качества (`eval/`).
Перекрытия разрешаются по приоритету паттерна (см. PrivacyPattern.priority).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import en_ner, ru_ner
from .mapping import to_canonical
from .patterns import (
    DEFAULT_PRIVACY_PATTERNS,
    EN_PATTERNS,
    RU_NUMERIC_PATTERNS,
)
from .types import DetectedEntity, Lang

# Приоритеты источников имён (regex-приоритеты заданы на самих паттернах).
_MORPH_PRIORITY = 20
_SPACY_PERSON_PRIORITY = 19
_SPACY_OTHER_PRIORITY = 16

_GAP_RE = re.compile(r"^[\s\-]*$")


@dataclass(frozen=True)
class DetectorConfig:
    """Конфигурация детектора — используется для сравнительной статистики."""

    name: str
    use_regex: bool = True
    use_morph: bool = False  # pymorphy ФИО (только RU)
    use_spacy: bool = False  # en_core_web_sm (только EN)
    use_ru_spacy: bool = False  # ru_core_news_sm (только RU, baseline)
    aggressive_names: bool = False  # EN: ORG/GPE → имя


# Внутреннее представление кандидата до разрешения перекрытий.
# (start, end, raw, prefix, canonical, source, priority)
_Candidate = tuple[int, int, str, str, "str | None", str, int]


def _default_patterns(lang: Lang):
    return (
        DEFAULT_PRIVACY_PATTERNS + RU_NUMERIC_PATTERNS
        if lang == Lang.RU
        else EN_PATTERNS
    )


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Убрать пробельные символы по краям спана (напр. хвостовой пробел телефона)."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _regex_candidates(text: str, lang: Lang, patterns=None) -> list[_Candidate]:
    patterns = _default_patterns(lang) if patterns is None else patterns
    out: list[_Candidate] = []
    for pat in patterns:
        regex = pat.compiled()
        canonical = to_canonical(pat.prefix, lang)
        for m in regex.finditer(text):
            if m.lastindex:  # есть группа захвата → берём именно её (напр. цифры CVC)
                start, end = m.span(1)
            else:
                start, end = m.span(0)
            start, end = _trim(text, start, end)
            if start < 0 or end <= start:
                continue
            out.append(
                (start, end, text[start:end], pat.prefix, canonical, "regex", pat.priority)
            )
    return out


def _morph_candidates(text: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for start, end, raw, prefix in ru_ner.collect_morph_name_spans(text):
        out.append((start, end, raw, prefix, "NAME", "morph", _MORPH_PRIORITY))
    return out


def _spacy_cands_from_raw(spans, lang: Lang, aggressive: bool) -> list[_Candidate]:
    person_labels = {"PERSON"} if lang == Lang.EN else {"PER"}
    out: list[_Candidate] = []
    for start, end, raw, label in spans:
        canonical = to_canonical(label, lang, aggressive_names=aggressive)
        if canonical is None:
            continue
        prio = _SPACY_PERSON_PRIORITY if label in person_labels else _SPACY_OTHER_PRIORITY
        out.append((start, end, raw, canonical + "_", canonical, "spacy", prio))
    return out


def _spacy_candidates(
    text: str, lang: Lang, aggressive: bool, precomputed=None
) -> list[_Candidate]:
    if precomputed is not None:
        spans = precomputed
    elif lang == Lang.EN:
        spans = en_ner.collect_spacy_en_spans(text)
    else:
        spans = ru_ner.collect_spacy_ru_spans(text)
    return _spacy_cands_from_raw(spans, lang, aggressive)


def _resolve_overlaps(cands: list[_Candidate]) -> list[DetectedEntity]:
    """Жадно выбрать непересекающиеся кандидаты: приоритет, затем длина, затем позиция."""
    cands = sorted(cands, key=lambda c: (-c[6], -(c[1] - c[0]), c[0]))
    accepted: list[tuple[int, int]] = []
    result: list[DetectedEntity] = []
    for start, end, raw, prefix, canonical, source, _prio in cands:
        if any(not (end <= a_start or start >= a_end) for a_start, a_end in accepted):
            continue
        accepted.append((start, end))
        result.append(DetectedEntity(start, end, raw, prefix, canonical, source))
    result.sort(key=lambda e: e.start)
    return result


def detect(
    text: str,
    lang: Lang,
    *,
    use_regex: bool = True,
    use_morph: bool = True,
    use_spacy: bool = True,
    use_ru_spacy: bool = False,
    aggressive_names: bool = False,
    regex_patterns=None,
    precomputed_spacy=None,
) -> list[DetectedEntity]:
    """Найти все PII в тексте и вернуть нормализованные спаны (без перекрытий).

    Флаги включают отдельные источники. По умолчанию для RU используется
    regex+морфология, для EN — regex+spaCy(en). `use_ru_spacy` подключает
    ru_core_news_sm (RU baseline для сравнения). `regex_patterns` позволяет
    переопределить набор regex-паттернов (используется токенизатором).
    `precomputed_spacy` — заранее вычисленные сырые спаны spaCy
    (для батч-оценки, чтобы не вызывать модель по одному документу).
    """
    if not text:
        return []
    cands: list[_Candidate] = []
    if use_regex:
        cands += _regex_candidates(text, lang, regex_patterns)
    if use_morph and lang == Lang.RU:
        cands += _morph_candidates(text)
    if lang == Lang.EN and use_spacy:
        cands += _spacy_candidates(text, Lang.EN, aggressive_names, precomputed_spacy)
    if lang == Lang.RU and use_ru_spacy:
        cands += _spacy_candidates(text, Lang.RU, aggressive_names, precomputed_spacy)
    return _resolve_overlaps(cands)


def detect_with_config(
    text: str, lang: Lang, cfg: DetectorConfig, precomputed_spacy=None
) -> list[DetectedEntity]:
    """Запустить detect() с флагами из конфигурации."""
    return detect(
        text,
        lang,
        use_regex=cfg.use_regex,
        use_morph=cfg.use_morph,
        use_spacy=cfg.use_spacy,
        use_ru_spacy=cfg.use_ru_spacy,
        aggressive_names=cfg.aggressive_names,
        precomputed_spacy=precomputed_spacy,
    )


def merge_adjacent_names(
    text: str, entities: list[DetectedEntity], name_type: str
) -> list[DetectedEntity]:
    """Склеить соседние спаны имени (ФАМИЛИЯ/ИМЯ/ОТЧЕСТВО → один NAME).

    Соседними считаются спаны типа `name_type`, между которыми только пробелы
    или дефисы. Нужно для честной оценки многословных ФИО («Игорь Петров»).
    """
    if not entities:
        return entities
    ents = sorted(entities, key=lambda e: e.start)
    merged: list[DetectedEntity] = []
    for ent in ents:
        if (
            merged
            and ent.canonical == name_type
            and merged[-1].canonical == name_type
            and merged[-1].end <= ent.start
            and _GAP_RE.match(text[merged[-1].end : ent.start])
        ):
            prev = merged[-1]
            merged[-1] = DetectedEntity(
                prev.start,
                ent.end,
                text[prev.start : ent.end],
                name_type + "_",
                name_type,
                prev.source if prev.source == ent.source else "mixed",
            )
        else:
            merged.append(ent)
    return merged


def to_gold_comparable(
    text: str,
    entities: list[DetectedEntity],
    lang: Lang,
    *,
    merge_names: bool = True,
) -> list[DetectedEntity]:
    """Подготовить найденные сущности к сравнению с разметкой.

    Отбрасывает сущности без канонического типа (canonical=None) и, при
    необходимости, склеивает соседние компоненты имени.
    """
    name_type = "NAME" if lang == Lang.RU else "NAME_STUDENT"
    if merge_names:
        entities = merge_adjacent_names(text, entities, name_type)
    return [e for e in entities if e.canonical is not None]


# --- Пресеты для сравнительной статистики ---
RU_PRESETS: list[DetectorConfig] = [
    DetectorConfig("regex_only", use_regex=True),
    DetectorConfig("regex+morph", use_regex=True, use_morph=True),
    DetectorConfig("regex+spacy_ru", use_regex=True, use_ru_spacy=True),
    DetectorConfig(
        "regex+morph+spacy_ru", use_regex=True, use_morph=True, use_ru_spacy=True
    ),
]

EN_PRESETS: list[DetectorConfig] = [
    DetectorConfig("regex_only", use_regex=True),
    DetectorConfig("regex+spacy", use_regex=True, use_spacy=True),
    DetectorConfig(
        "regex+spacy_aggr", use_regex=True, use_spacy=True, aggressive_names=True
    ),
]


def presets(lang: Lang) -> list[DetectorConfig]:
    return RU_PRESETS if lang == Lang.RU else EN_PRESETS

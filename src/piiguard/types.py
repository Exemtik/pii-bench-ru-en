"""Общие типы данных проекта: язык, обнаруженная сущность, эталонный спан.

Модуль не зависит ни от pymorphy3, ни от spaCy, поэтому его можно импортировать
из любого места (детектор, токенизатор, метрики) без тяжёлых зависимостей.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Lang(str, Enum):
    """Язык анализируемого текста."""

    RU = "ru"
    EN = "en"


# Канонические типы PII из разметки датасетов. Метрики считаются ТОЛЬКО по этим
# типам — всё, что детектор находит вне набора, в скоринге игнорируется.
# RU: hivetrace/pii-bench (13 типов).
RU_CANONICAL_TYPES: tuple[str, ...] = (
    "NAME",
    "PHONE_NUMBER",
    "EMAIL",
    "ADDRESS",
    "BANK_CARD_NUMBER",
    "CVC",
    "INN",
    "KPP",
    "OGRN",
    "OGRNIP",
    "SNILS",
    "PASSPORT_NUMBER",
    "TOKEN",
)

# EN: Kaggle alejopaullier/pii-external-dataset.
# Официально 7 типов соревнования; ID_NUM в этих данных фактически не встречается,
# но оставляем его в наборе для полноты (recall по нему будет неопределён/0).
EN_CANONICAL_TYPES: tuple[str, ...] = (
    "NAME_STUDENT",
    "EMAIL",
    "PHONE_NUM",
    "STREET_ADDRESS",
    "URL_PERSONAL",
    "USERNAME",
    "ID_NUM",
)


def canonical_types(lang: Lang) -> tuple[str, ...]:
    """Вернуть канонический набор типов для языка."""
    return RU_CANONICAL_TYPES if lang == Lang.RU else EN_CANONICAL_TYPES


@dataclass(frozen=True)
class DetectedEntity:
    """Один найденный детектором фрагмент PII.

    Поля:
    - start, end: символьные оффсеты в исходном тексте (end-exclusive).
    - raw: сам найденный текст (text[start:end]).
    - prefix: префикс токена для маскирования, например "EMAIL_", "ИМЯ_".
      Из него строится токен вида [EMAIL_1]. Всегда заканчивается на "_".
    - canonical: канонический тип для оценки качества (см. *_CANONICAL_TYPES)
      или None, если тип не входит в размеченный набор (тогда сущность
      маскируется, но не участвует в метриках).
    - source: чем найдено — "regex" | "morph" | "spacy".
    """

    start: int
    end: int
    raw: str
    prefix: str
    canonical: str | None
    source: str


@dataclass(frozen=True)
class GoldSpan:
    """Эталонный (размеченный) фрагмент PII из датасета.

    start, end — символьные оффсеты (end-exclusive); type — канонический тип;
    text — размеченное значение (text[start:end]).
    """

    start: int
    end: int
    type: str
    text: str


@dataclass(frozen=True)
class Doc:
    """Один документ датасета: текст + эталонная разметка.

    Поля токенов (tokens / token_offsets / gold_labels) заполняются только для
    английского датасета (BIO на уровне токенов) и нужны для токен-метрики;
    для русского они равны None.
    """

    text: str
    gold: list[GoldSpan]
    meta: dict | None = None
    tokens: list[str] | None = None
    token_offsets: list[tuple[int, int]] | None = None
    gold_labels: list[str] | None = None

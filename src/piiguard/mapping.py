"""Нормализация внутренних меток детектора в канонические типы датасетов.

Детектор выдаёт «внутренние» метки трёх видов:
- префиксы regex-паттернов: "EMAIL_", "ТЕЛЕФОН_", "BANK_CARD_", …;
- морфологические префиксы ФИО: "ФАМИЛИЯ_", "ИМЯ_", "ОТЧЕСТВО_";
- метки сущностей spaCy: "PERSON"/"ORG"/"GPE" (EN), "PER"/"LOC"/"ORG" (RU).

`to_canonical()` приводит их к именам типов из разметки (см. types.py).
Возврат None означает «не входит в размеченный набор» → такая сущность
маскируется токенизатором, но НЕ участвует в подсчёте метрик.
"""

from __future__ import annotations

from .types import Lang

# Внутренний префикс / метка → канонический тип (русский датасет pii-bench).
_RU_MAP: dict[str, str | None] = {
    # regex-форматы
    "EMAIL_": "EMAIL",
    "ТЕЛЕФОН_": "PHONE_NUMBER",
    "ПАСПОРТ_": "PASSPORT_NUMBER",
    "СНИЛС_": "SNILS",
    "ИНН_": "INN",
    "KPP_": "KPP",
    "OGRN_": "OGRN",
    "OGRNIP_": "OGRNIP",
    "CVC_": "CVC",
    "BANK_CARD_": "BANK_CARD_NUMBER",
    "TOKEN_": "TOKEN",
    # форматы без соответствующего gold-типа — не оцениваем
    "ДАТА_": None,
    "КОД_ПОДРАЗДЕЛЕНИЯ_": None,
    # морфология ФИО
    "ФАМИЛИЯ_": "NAME",
    "ИМЯ_": "NAME",
    "ОТЧЕСТВО_": "NAME",
    # spaCy ru_core_news_sm
    "PER": "NAME",
    "LOC": "ADDRESS",
    "ORG": None,
}

# Внутренний префикс / метка → канонический тип (английский Kaggle-датасет).
_EN_MAP: dict[str, str | None] = {
    "EMAIL_": "EMAIL",
    "URL_PERSONAL_": "URL_PERSONAL",
    "USERNAME_": "USERNAME",
    "STREET_ADDRESS_": "STREET_ADDRESS",
    "PHONE_NUM_": "PHONE_NUM",
    # spaCy en_core_web_sm
    "PERSON": "NAME_STUDENT",
}

# Метки spaCy, которые превращаются в имя ТОЛЬКО при aggressive_names=True
# (модель часто помечает выдуманные имена как ORG/GPE).
_EN_AGGRESSIVE: dict[str, str] = {
    "ORG": "NAME_STUDENT",
    "GPE": "NAME_STUDENT",
}


def to_canonical(label: str, lang: Lang, *, aggressive_names: bool = False) -> str | None:
    """Привести внутреннюю метку к каноническому типу датасета.

    label — префикс regex/морфологии (заканчивается на "_") или метка spaCy.
    Возвращает имя канонического типа или None (вне размеченного набора).
    """
    if lang == Lang.RU:
        return _RU_MAP.get(label)

    if label in _EN_MAP:
        return _EN_MAP[label]
    if aggressive_names and label in _EN_AGGRESSIVE:
        return _EN_AGGRESSIVE[label]
    return None

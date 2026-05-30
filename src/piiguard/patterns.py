from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Pattern

# pymorphy3 используется только для морфологического распознавания отдельных
# компонентов ФИО без опоры на текстовые метки вроде "фамилия" или "имя".
import pymorphy3


@dataclass(frozen=True)
class PrivacyPattern:
    """Описание одного regex-паттерна чувствительных данных.

    Используется одновременно:
    - для токенизации перед LLM
    - для маскирования в Langfuse
    """

    # Префикс LLM-токена: [<prefix><n>]
    prefix: str
    # Regex-паттерн для поиска чувствительных данных.
    regex: str | Pattern[str]
    # Маска для Langfuse. Если не задана — строится автоматически из prefix.
    mask_token: str | None = None
    # Приоритет при разрешении перекрытий в detect(): чем больше — тем выше.
    # Специфичные структурные паттерны (email, токен, телефон с префиксом) имеют
    # высокий приоритет; «голые» последовательности цифр — низкий. Это нужно,
    # чтобы, например, 11-значный телефон не был ошибочно помечен как СНИЛС.
    priority: int = 10

    def compiled(self) -> Pattern[str]:
        """Вернуть скомпилированный regex."""
        return re.compile(self.regex) if isinstance(self.regex, str) else self.regex

    @property
    def trace_mask_token(self) -> str:
        """Вернуть токен-маску для Langfuse, например [СНИЛС]."""
        return self.mask_token or f"[{self.prefix.rstrip('_')}]"


# Глобальный морфологический анализатор для standalone-компонентов ФИО.
_MORPH = pymorphy3.MorphAnalyzer()

# Морфологические теги pymorphy3 для отдельных компонентов ФИО.
# Surn -> фамилия, Name -> имя, Patr -> отчество.
_STANDALONE_NAME_TAGS: tuple[tuple[str, str, str], ...] = (
    ("Surn", "ФАМИЛИЯ_", "[ФАМИЛИЯ]"),
    ("Name", "ИМЯ_", "[ИМЯ]"),
    ("Patr", "ОТЧЕСТВО_", "[ОТЧЕСТВО]"),
)

# Нормальные формы слов, после которых не нужно включать standalone-распознавание ФИО.
# Это убирает нежелательное поведение вроде:
#   "девичья фамилия Петрова" -> маскировать только потому, что Петрова похожа на фамилию.
_STANDALONE_NAME_CONTEXT_BLOCKLIST = {
    "фамилия",
    "имя",
    "отчество",
    "девичий",
    "фио",
}

# Слова-кандидаты для морфологического разбора.
_WORD_RE = re.compile(r"[А-Яа-яЁё-]+")


@lru_cache(maxsize=None)
def _normal_form(word: str) -> str:
    """Вернуть нормальную форму слова через pymorphy3."""
    parsed = _MORPH.parse(word)[0]
    return parsed.normal_form.lower()


@lru_cache(maxsize=None)
def _resolve_standalone_name(word: str) -> tuple[str, str] | None:
    """Определить слово как фамилию / имя / отчество по pymorphy3.

    Примеры:
    - Иванов -> ФАМИЛИЯ_
    - Иван -> ИМЯ_
    - Иванович -> ОТЧЕСТВО_
    """
    if not word or not word[0].isupper():
        return None

    parses = _MORPH.parse(word)
    for grammeme, prefix, mask_token in _STANDALONE_NAME_TAGS:
        for parsed in parses[:5]:
            if grammeme in parsed.tag:
                return prefix, mask_token
    return None


def _has_overlap(start: int, end: int, replacements: list[tuple[int, int, str]]) -> bool:
    """Проверить, пересекается ли новая замена с уже найденной."""
    return any(
        not (end <= rep_start or start >= rep_end)
        for rep_start, rep_end, _ in replacements
    )


def _has_blocking_name_context(index: int, words: list[re.Match[str]]) -> bool:
    """Проверить, что перед словом нет контекста-метки, блокирующего standalone-FIO.

    Пример блокировки:
    - "фамилия Иванов"
    - "девичья фамилия Петрова"
    - "отчество Иванович"
    """
    prev_forms = {
        _normal_form(words[index - 1].group(0)) if index - 1 >= 0 else None,
        _normal_form(words[index - 2].group(0)) if index - 2 >= 0 else None,
    }
    prev_forms.discard(None)
    return any(form in _STANDALONE_NAME_CONTEXT_BLOCKLIST for form in prev_forms)


def replace_morph_name_fields(
    text: str,
    resolver: Callable[[str, str, str], str],
) -> str:
    """Заменить standalone-компоненты ФИО, найденные через pymorphy3.

    Функция не использует текстовые метки вроде "фамилия Иванов".
    Она смотрит только на сами слова и определяет, являются ли они:
    - фамилией
    - именем
    - отчеством

    resolver принимает:
    - prefix: префикс токена для LLM
    - mask_token: маска для Langfuse
    - raw: исходное найденное значение
    """
    words = list(_WORD_RE.finditer(text))
    replacements: list[tuple[int, int, str]] = []

    for idx, word_match in enumerate(words):
        start, end = word_match.span()
        if _has_overlap(start, end, replacements):
            continue
        if _has_blocking_name_context(idx, words):
            continue
        resolved = _resolve_standalone_name(word_match.group(0))
        if not resolved:
            continue
        prefix, mask_token = resolved
        replacements.append((start, end, resolver(prefix, mask_token, word_match.group(0))))

    if not replacements:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end, replacement in sorted(replacements, key=lambda item: item[0]):
        if start < cursor:
            continue
        parts.append(text[cursor:start])
        parts.append(replacement)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


# Основной реестр regex-паттернов чувствительных данных.
# Здесь оставлены только простые regex-паттерны для числовых/форматных значений.
# ФИО обрабатывается отдельно через replace_morph_name_fields().
DEFAULT_PRIVACY_PATTERNS: list[PrivacyPattern] = [
    # Email должен идти раньше более общих текстовых паттернов.
    PrivacyPattern(
        "EMAIL_",
        r"(?<![\w.@+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![\w.@+-])",
        "[EMAIL]",
        priority=40,
    ),
    # Российские телефоны: +7..., 8..., с необязательными разделителями.
    PrivacyPattern(
        "ТЕЛЕФОН_",
        r"(?<!\d)(?:\+7|8)[\s\-()]*(?:\d[\s\-()]*){10}(?!\d)",
        "[ТЕЛЕФОН]",
        priority=30,
    ),
    # Паспорт РФ: серия + номер, например 1234 567890 (а также «слитные» 10 цифр).
    PrivacyPattern(
        "ПАСПОРТ_",
        r"(?<!\d)\d{4}\s*\d{6}(?!\d)",
        "[ПАСПОРТ]",
        priority=22,
    ),
    # СНИЛС: 11 цифр, в том числе формат 123-456-789 01.
    # Приоритет выше КОД_ПОДРАЗДЕЛЕНИЯ (3-3), иначе «123-456-789 64» перехватывался
    # бы паттерном кода подразделения по его префиксу «123-456».
    PrivacyPattern(
        "СНИЛС_",
        r"(?<!\d)(?:\d{3}[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{2}|\d{11})(?!\d)",
        "[СНИЛС]",
        priority=19,
    ),
    # Дата в формате dd.mm.yyyy.
    PrivacyPattern(
        "ДАТА_",
        r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:19|20)\d{2}(?!\d)",
        "[ДАТА]",
        priority=18,
    ),
    # Дата в формате yyyy-mm-dd.
    PrivacyPattern(
        "ДАТА_",
        r"(?<!\d)(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])(?!\d)",
        "[ДАТА]",
        priority=18,
    ),
    # ИНН физлица: 12 цифр.
    PrivacyPattern(
        "ИНН_",
        r"(?<!\d)\d{12}(?!\d)",
        "[ИНН]",
        priority=20,
    ),
    # Код подразделения: 450-000.
    PrivacyPattern(
        "КОД_ПОДРАЗДЕЛЕНИЯ_",
        r"(?<!\d)\d{3}-\d{3}(?!\d)",
        "[КОД_ПОДРАЗДЕЛЕНИЯ]",
        priority=18,
    ),
]


# ---------------------------------------------------------------------------
# Дополнительные русские числовые/форматные паттерны (расширение покрытия).
#
# Их нет в исходном DEFAULT-наборе. Порядок и приоритеты подобраны так, чтобы
# длина цифровой последовательности служила дискриминатором типа:
#   3=CVC, 9=КПП, 10=ИНН-юрлица/паспорт, 11=СНИЛС/телефон, 12=ИНН-физлица,
#   13=ОГРН, 15=ОГРНИП, 16=номер карты.
# Принципиально неразрешимая коллизия: 10 слитных цифр = ИНН юрлица ИЛИ паспорт.
# Контекстные паттерны (с приставкой «ИНН»/«паспорт») разводят большинство
# реальных случаев; для остального по умолчанию выигрывает паспорт.
# ---------------------------------------------------------------------------
RU_NUMERIC_PATTERNS: list[PrivacyPattern] = [
    # --- TOKEN: API-ключи, JWT, длинные hex/base64 ---
    PrivacyPattern(
        "TOKEN_",
        r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+",  # JWT
        "[TOKEN]",
        priority=38,
    ),
    PrivacyPattern(
        "TOKEN_",
        r"(?<![A-Za-z0-9])(?:api|key|token|secret|sk|pk)[_-][A-Za-z0-9]{12,}",
        "[TOKEN]",
        priority=36,
    ),
    PrivacyPattern(
        "TOKEN_",
        r"(?<![A-Za-z0-9])[0-9a-fA-F]{32,}(?![A-Za-z0-9])",  # длинный hex
        "[TOKEN]",
        priority=35,
    ),
    # --- Паспорт с явными словами «серия … номер …» ---
    PrivacyPattern(
        "ПАСПОРТ_",
        r"(?i)сери[яи]\s*\d{4}\s*(?:номер|№)?\s*\d{6}",
        "[ПАСПОРТ]",
        priority=32,
    ),
    # --- Номер банковской карты: 16 цифр, слитно или группами по 4 ---
    PrivacyPattern(
        "BANK_CARD_",
        r"(?<!\d)(?:\d{4}[ \-]\d{4}[ \-]\d{4}[ \-]\d{4}|\d{16})(?!\d)",
        "[BANK_CARD]",
        priority=30,
    ),
    # --- Телефон, начинающийся со слитной 7 (без +): 74951234567 ---
    PrivacyPattern(
        "ТЕЛЕФОН_",
        r"(?<![\d+])7(?:[\s\-()]*\d){10}(?!\d)",
        "[ТЕЛЕФОН]",
        priority=29,
    ),
    # --- ИНН с контекстным словом: захватываем только цифры (группа 1) ---
    PrivacyPattern(
        "ИНН_",
        r"(?i)\bинн\b[^\d]{0,12}(\d{12}|\d{10})(?!\d)",
        "[ИНН]",
        priority=28,
    ),
    # --- ОГРНИП: 15 цифр ---
    PrivacyPattern(
        "OGRNIP_",
        r"(?<!\d)\d{15}(?!\d)",
        "[OGRNIP]",
        priority=26,
    ),
    # --- ОГРН: 13 цифр ---
    PrivacyPattern(
        "OGRN_",
        r"(?<!\d)\d{13}(?!\d)",
        "[OGRN]",
        priority=26,
    ),
    # --- CVC/CVV: 3 цифры рядом со словом-контекстом (захват группы 1) ---
    # Окно расширено до 40 не-цифр: в данных «код …, это 472» контекст далеко.
    PrivacyPattern(
        "CVC_",
        r"(?i)(?:cvc|cvv|код[а-я]*)[^\d]{0,40}?(\d{3})(?!\d)",
        "[CVC]",
        priority=24,
    ),
    # --- КПП: 9 цифр ---
    PrivacyPattern(
        "KPP_",
        r"(?<!\d)\d{9}(?!\d)",
        "[KPP]",
        priority=20,
    ),
    # --- ИНН юрлица без контекста: 10 цифр (низкий приоритет — коллизия с паспортом) ---
    PrivacyPattern(
        "ИНН_",
        r"(?<!\d)\d{10}(?!\d)",
        "[ИНН]",
        priority=11,
    ),
]


# ---------------------------------------------------------------------------
# Английские паттерны для Kaggle pii-external-dataset.
# Имена (NAME_STUDENT) детектируются НЕ здесь, а через spaCy (см. en_ner.py).
# STREET_ADDRESS и USERNAME заведомо имеют низкий recall — это отражается в отчёте.
# ---------------------------------------------------------------------------
EN_PATTERNS: list[PrivacyPattern] = [
    # Email (тот же паттерн, что и в RU-наборе).
    PrivacyPattern(
        "EMAIL_",
        r"(?<![\w.@+-])([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![\w.@+-])",
        "[EMAIL]",
        priority=40,
    ),
    # Личные URL.
    PrivacyPattern(
        "URL_PERSONAL_",
        r"(?i)\b(?:https?://|www\.)[^\s,()<>\"']+",
        "[URL]",
        priority=35,
    ),
    # Username: @handle или явная метка username/login.
    PrivacyPattern(
        "USERNAME_",
        r"(?<![\w@])@[A-Za-z0-9][A-Za-z0-9_.]{2,}",
        "[USERNAME]",
        priority=24,
    ),
    # Уличный адрес: «<число> <Слова> <тип улицы>».
    PrivacyPattern(
        "STREET_ADDRESS_",
        r"\b\d{1,5}\s+(?:[A-Z][A-Za-z.]+\s+){1,4}"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|"
        r"Court|Ct|Way|Place|Pl|Square|Sq|Terrace|Ter)\b\.?",
        "[STREET_ADDRESS]",
        priority=22,
    ),
    # Телефон: намеренно пермиссивный, ловит форматы вроде «(95) 94215-7906».
    PrivacyPattern(
        "PHONE_NUM_",
        r"(?<![\w.])(?:\(\d{1,4}\)[\s.-]*)?\d[\d\s().-]{6,}\d(?![\w.])",
        "[PHONE]",
        priority=18,
    ),
]

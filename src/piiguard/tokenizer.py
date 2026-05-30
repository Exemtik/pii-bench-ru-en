from __future__ import annotations

import re
from typing import Any, Mapping

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from .detect import detect
from .patterns import PrivacyPattern
from .types import Lang

TokenMap = dict[str, str]
_TOKEN_RE = re.compile(r"\[[А-ЯA-ZЁ0-9_]+\]")


def _next_token(prefix: str, token_map: Mapping[str, str]) -> str:
    max_idx = 0
    token_re = re.compile(r"^\[" + re.escape(prefix) + r"(\d+)\]$")
    for token in token_map.keys():
        m = token_re.match(token)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return f"[{prefix}{max_idx + 1}]"


def _find_existing_token(value: str, token_map: Mapping[str, str]) -> str | None:
    for token, raw in token_map.items():
        if raw == value:
            return token
    return None


def tokenize_text(
    text: str,
    token_map: Mapping[str, str] | None = None,
    patterns: list[PrivacyPattern] | None = None,
    lang: str | Lang = "ru",
) -> tuple[str, TokenMap]:
    """Заменить чувствительные подстроки на стабильные токены [PREFIX<n>].

    Реализовано поверх единого детектора `detect()`:
    1. находим все спаны PII (ФИО через pymorphy для RU / spaCy для EN +
       regex-форматы);
    2. слева направо присваиваем токены (одинаковое значение → один токен);
    3. подставляем их справа налево, чтобы не сбить оффсеты.

    `patterns` переопределяет набор regex-паттернов (обратная совместимость).
    `lang` выбирает языковые источники: "ru" → regex+морфология,
    "en" → regex+spaCy(en).
    """
    if not text:
        return text, dict(token_map or {})

    lang_enum = Lang(lang)
    entities = detect(
        text,
        lang_enum,
        use_regex=True,
        use_morph=(lang_enum == Lang.RU),
        use_spacy=(lang_enum == Lang.EN),
        use_ru_spacy=False,
        regex_patterns=patterns,
    )
    return mask_entities(text, entities, token_map)


def mask_entities(text, entities, token_map=None) -> tuple[str, TokenMap]:
    """Подставить токены вместо найденных сущностей (общее ядро маскирования).

    1. слева направо присваиваем токены (одинаковое значение → один токен);
    2. подставляем их справа налево, чтобы не сбить оффсеты.

    Используется и `tokenize_text` (спаны от детектора), и построением
    параллельного корпуса (спаны от эталонной разметки).
    """
    updated: TokenMap = dict(token_map or {})

    # Шаг 1: присвоить токены в порядке появления (стабильная нумерация _1, _2, …).
    assignments: list[tuple[int, int, str]] = []
    for ent in sorted(entities, key=lambda e: e.start):
        raw = ent.raw
        if _TOKEN_RE.fullmatch(raw):
            continue
        existing = _find_existing_token(raw, updated)
        if existing:
            token = existing
        else:
            token = _next_token(ent.prefix, updated)
            updated[token] = raw
        assignments.append((ent.start, ent.end, token))

    # Шаг 2: подставить справа налево.
    result = text
    for start, end, token in sorted(assignments, key=lambda a: a[0], reverse=True):
        result = result[:start] + token + result[end:]

    return result, updated


def detokenize_text(text: str, token_map: Mapping[str, str] | None = None) -> str:
    if not text or not token_map:
        return text
    result = text
    for token, raw in sorted(token_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        result = result.replace(token, raw)
    return result


def tokenize_obj(value: Any, token_map: Mapping[str, str] | None = None) -> tuple[Any, TokenMap]:
    updated: TokenMap = dict(token_map or {})
    if isinstance(value, str):
        return tokenize_text(value, updated)
    if isinstance(value, list):
        items = []
        for item in value:
            tokenized, updated = tokenize_obj(item, updated)
            items.append(tokenized)
        return items, updated
    if isinstance(value, tuple):
        items = []
        for item in value:
            tokenized, updated = tokenize_obj(item, updated)
            items.append(tokenized)
        return tuple(items), updated
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            tokenized, updated = tokenize_obj(v, updated)
            out[k] = tokenized
        return out, updated
    return value, updated


def detokenize_obj(value: Any, token_map: Mapping[str, str] | None = None) -> Any:
    if isinstance(value, str):
        return detokenize_text(value, token_map)
    if isinstance(value, list):
        return [detokenize_obj(item, token_map) for item in value]
    if isinstance(value, tuple):
        return tuple(detokenize_obj(item, token_map) for item in value)
    if isinstance(value, dict):
        return {k: detokenize_obj(v, token_map) for k, v in value.items()}
    return value


def tokenize_message(message: BaseMessage | dict[str, Any], token_map: Mapping[str, str] | None = None) -> tuple[BaseMessage | dict[str, Any], TokenMap]:
    updated: TokenMap = dict(token_map or {})
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            tokenized, updated = tokenize_text(content, updated)
            return {**message, "content": tokenized}, updated
        return message, updated

    content = getattr(message, "content", None)
    if not isinstance(content, str):
        return message, updated

    tokenized, updated = tokenize_text(content, updated)
    if tokenized == content:
        return message, updated

    if isinstance(message, HumanMessage):
        return HumanMessage(content=tokenized, id=message.id, name=message.name, additional_kwargs=message.additional_kwargs, response_metadata=message.response_metadata), updated
    if isinstance(message, AIMessage):
        return AIMessage(content=tokenized, id=message.id, name=message.name, additional_kwargs=message.additional_kwargs, response_metadata=message.response_metadata, tool_calls=message.tool_calls), updated
    if isinstance(message, SystemMessage):
        return SystemMessage(content=tokenized, id=message.id, name=message.name, additional_kwargs=message.additional_kwargs, response_metadata=message.response_metadata), updated
    if isinstance(message, ToolMessage):
        return ToolMessage(content=tokenized, tool_call_id=message.tool_call_id, id=message.id, name=message.name, additional_kwargs=message.additional_kwargs, response_metadata=message.response_metadata), updated
    return message, updated


def tokenize_messages(messages: list[BaseMessage | dict[str, Any]], token_map: Mapping[str, str] | None = None) -> tuple[list[BaseMessage | dict[str, Any]], TokenMap]:
    updated: TokenMap = dict(token_map or {})
    out = []
    for msg in messages:
        tokenized, updated = tokenize_message(msg, updated)
        out.append(tokenized)
    return out, updated
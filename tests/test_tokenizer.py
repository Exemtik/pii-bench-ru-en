"""Регрессионные тесты публичного API токенизатора (round-trip, стабильность)."""

from piiguard import detokenize_text, tokenize_text
from piiguard.patterns import PrivacyPattern


def test_roundtrip_ru():
    t = "Игорь Петров, тел +79251234567, почта ivan@mail.ru"
    masked, tm = tokenize_text(t)
    assert "Игорь" not in masked and "+79251234567" not in masked and "ivan@mail.ru" not in masked
    assert detokenize_text(masked, tm) == t


def test_token_format_and_numbering():
    t = "Иван Иванов и Пётр Петров"
    masked, tm = tokenize_text(t)
    # имена маскируются гранулярно, нумерация по порядку появления
    assert "[ИМЯ_1]" in masked and "[ФАМИЛИЯ_1]" in masked
    assert "[ИМЯ_2]" in masked and "[ФАМИЛИЯ_2]" in masked


def test_dedup_same_value_same_token():
    t = "почта a@b.ru и снова a@b.ru"
    masked, tm = tokenize_text(t)
    assert masked.count("[EMAIL_1]") == 2
    assert len([k for k in tm if k.startswith("[EMAIL_")]) == 1


def test_custom_patterns_override():
    pats = [PrivacyPattern("CODE_", r"\bSECRET-\d+\b", "[CODE]", priority=50)]
    masked, tm = tokenize_text("ключ SECRET-42 тут", patterns=pats)
    assert "[CODE_1]" in masked
    assert tm["[CODE_1]"] == "SECRET-42"


def test_empty_text():
    assert tokenize_text("") == ("", {})


def test_idempotent_on_tokens():
    # повторная токенизация уже замаскированного текста не плодит токены поверх токенов
    masked, tm = tokenize_text("почта a@b.ru")
    masked2, tm2 = tokenize_text(masked, tm)
    assert masked2 == masked

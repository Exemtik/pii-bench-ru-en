"""Тесты ядра обнаружения: regex-типы, морфология ФИО, слияние имён, перекрытия."""

import pytest

import spacy

from piiguard import Lang, detect, merge_adjacent_names


def _model(name: str) -> bool:
    try:
        spacy.load(name)
        return True
    except Exception:
        return False


def test_ru_regex_types():
    t = (
        "email a@b.ru, тел +79251234567, карта 5536913745628391, "
        "инн 502412345682, снилс 123-456-789 64"
    )
    cano = {e.canonical for e in detect(t, Lang.RU)}
    assert {"EMAIL", "PHONE_NUMBER", "BANK_CARD_NUMBER", "INN", "SNILS"} <= cano


def test_ru_morph_names_and_merge():
    t = "Игорь Петров пришёл"
    ents = detect(t, Lang.RU, use_morph=True, use_spacy=False)
    names = [e for e in ents if e.canonical == "NAME"]
    assert len(names) == 2
    merged = [e for e in merge_adjacent_names(t, ents, "NAME") if e.canonical == "NAME"]
    assert len(merged) == 1
    assert merged[0].raw == "Игорь Петров"


def test_inflected_name_detected():
    # косвенный падеж: морфология должна узнать имя
    ents = detect("встретил Игоря Волкова", Lang.RU, use_morph=True)
    assert any(e.canonical == "NAME" for e in ents)


def test_phone_not_snils():
    ents = detect("звони 89161234567", Lang.RU)
    assert any(e.canonical == "PHONE_NUMBER" for e in ents)
    assert all(e.canonical != "SNILS" for e in ents)


def test_cvc_with_context():
    cano = {e.canonical for e in detect("нужен CVC, вот 319", Lang.RU)}
    assert "CVC" in cano


def test_name_context_blocklist():
    # после метки «фамилия» слово не должно помечаться как standalone-ФИО
    ents = detect("девичья фамилия Петрова", Lang.RU, use_morph=True)
    assert all(e.canonical != "NAME" for e in ents)


def test_date_not_scored_but_other_kept():
    ents = detect("дата 01.02.2020 и почта a@b.ru", Lang.RU)
    # ДАТА маскируется, но canonical=None (не оценивается)
    assert any(e.prefix == "ДАТА_" and e.canonical is None for e in ents)
    assert any(e.canonical == "EMAIL" for e in ents)


@pytest.mark.skipif(not _model("en_core_web_sm"), reason="нет модели en_core_web_sm")
def test_en_person_detected():
    ents = detect("Hi, I am John Smith.", Lang.EN, aggressive_names=False)
    assert any(e.canonical == "NAME_STUDENT" for e in ents)


@pytest.mark.skipif(not _model("en_core_web_sm"), reason="нет модели en_core_web_sm")
def test_en_aggressive_catches_org_name():
    base = detect("Sincerely, Aaliyah Popova", Lang.EN, aggressive_names=False)
    aggr = detect("Sincerely, Aaliyah Popova", Lang.EN, aggressive_names=True)
    assert not any(e.canonical == "NAME_STUDENT" for e in base)
    assert any(e.canonical == "NAME_STUDENT" for e in aggr)

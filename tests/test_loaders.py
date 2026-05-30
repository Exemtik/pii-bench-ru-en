"""Тесты загрузчиков: EN BIO→спаны (на мини-csv) и RU parquet (если данные есть)."""

import pandas as pd
import pytest

from piiguard.data import en_loader, ru_loader


def test_en_loader_bio_to_spans(tmp_path):
    df = pd.DataFrame(
        [
            {
                "document": 1,
                "text": "My name is John Smith",
                "tokens": str(["My", "name", "is", "John", "Smith"]),
                "labels": str(["O", "O", "O", "B-NAME_STUDENT", "I-NAME_STUDENT"]),
                "trailing_whitespace": str([True, True, True, True, False]),
            }
        ]
    )
    path = tmp_path / "mini.csv"
    df.to_csv(path, index=False)

    docs = en_loader.load(path)
    assert len(docs) == 1
    gold = docs[0].gold
    assert len(gold) == 1
    assert gold[0].type == "NAME_STUDENT"
    assert gold[0].text == "John Smith"
    assert docs[0].text[gold[0].start : gold[0].end] == "John Smith"


def test_ru_loader_if_present():
    if not (ru_loader.DEFAULT_RU_DIR / "entity-00000-of-00001.parquet").exists():
        pytest.skip("нет локальных данных RU")
    docs = ru_loader.load("entity")
    assert docs
    mismatches = sum(
        1 for d in docs[:100] for s in d.gold if d.text[s.start : s.end] != s.text
    )
    assert mismatches == 0

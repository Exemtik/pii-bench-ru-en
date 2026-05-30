"""Тесты построения параллельного корпуса (обе маски, обратимость)."""

from piiguard import detokenize_text
from piiguard.corpus import build_parallel_corpus, doc_to_record, mask_with_gold
from piiguard.types import Doc, GoldSpan, Lang

TEXT = "Игорь Петров написал на a@b.ru"


def _gold():
    i = TEXT.index("a@b.ru")
    return [GoldSpan(0, 12, "NAME", "Игорь Петров"), GoldSpan(i, i + 6, "EMAIL", "a@b.ru")]


def test_gold_mask_reversible():
    masked, tm = mask_with_gold(TEXT, _gold())
    assert "[NAME_1]" in masked and "[EMAIL_1]" in masked
    assert "Игорь Петров" not in masked
    assert detokenize_text(masked, tm) == TEXT


def test_record_has_both_masks_and_reversible():
    doc = Doc(text=TEXT, gold=_gold(), meta={"id": "x", "domain": "TEST"})
    rec = doc_to_record(doc, Lang.RU)
    for key in ("text", "masked_gold", "token_map_gold", "masked_pred", "token_map_pred"):
        assert key in rec
    assert rec["n_gold"] == 2
    assert detokenize_text(rec["masked_gold"], rec["token_map_gold"]) == TEXT
    assert detokenize_text(rec["masked_pred"], rec["token_map_pred"]) == TEXT


def test_build_parallel_corpus_ru():
    docs = [Doc(text=TEXT, gold=_gold(), meta={"id": "x", "domain": "TEST"})]
    recs = build_parallel_corpus(Lang.RU, docs, log=lambda *_: None)
    assert len(recs) == 1
    assert recs[0]["lang"] == "ru"
    # детектор тоже должен замаскировать имя и email
    assert "Игорь" not in recs[0]["masked_pred"]

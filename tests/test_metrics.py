"""Тесты метрик: char-overlap, span (exact/overlap), токен-F_beta."""

from piiguard.evaluation import char_overlap_metrics, span_match_metrics, token_fbeta_metrics
from piiguard.types import DetectedEntity, Doc, GoldSpan


def _pred(s, e, t):
    return DetectedEntity(s, e, "x", t + "_", t, "regex")


def test_char_overlap_perfect():
    gold = [GoldSpan(0, 5, "NAME", "Игорь")]
    pred = [_pred(0, 5, "NAME")]
    m = char_overlap_metrics([(gold, pred)])
    assert m["micro"]["f1"] == 1.0


def test_char_overlap_partial_recall():
    gold = [GoldSpan(0, 12, "NAME", "Игорь Петров")]
    pred = [_pred(0, 5, "NAME")]  # поймали только "Игорь"
    m = char_overlap_metrics([(gold, pred)])
    assert m["per_type"]["NAME"]["precision"] == 1.0
    assert abs(m["per_type"]["NAME"]["recall"] - 5 / 12) < 1e-9


def test_char_wrong_type_is_fp_and_fn():
    gold = [GoldSpan(0, 4, "EMAIL", "abcd")]
    pred = [_pred(0, 4, "PHONE_NUMBER")]
    m = char_overlap_metrics([(gold, pred)])
    assert m["per_type"]["EMAIL"]["recall"] == 0.0
    assert m["per_type"]["PHONE_NUMBER"]["precision"] == 0.0


def test_span_exact_vs_overlap():
    gold = [GoldSpan(0, 12, "NAME", "x" * 12)]
    pred = [_pred(0, 5, "NAME")]
    assert span_match_metrics([(gold, pred)], "exact")["micro"]["f1"] == 0.0
    assert span_match_metrics([(gold, pred)], "overlap")["micro"]["recall"] == 1.0


def test_token_fbeta():
    doc = Doc(
        text="John lives here",
        gold=[GoldSpan(0, 4, "NAME_STUDENT", "John")],
        tokens=["John", "lives", "here"],
        token_offsets=[(0, 4), (5, 10), (11, 15)],
        gold_labels=["B-NAME_STUDENT", "O", "O"],
    )
    preds = [[_pred(0, 4, "NAME_STUDENT")]]
    m = token_fbeta_metrics([doc], preds, beta=5)
    assert m["micro"]["f5"] == 1.0

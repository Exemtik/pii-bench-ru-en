"""Метрики качества обнаружения PII.

Все метрики работают на парах (gold-спаны, предсказанные спаны) для каждого
документа и агрегируются по корпусу. Реализованы без внешних зависимостей
(в окружении нет seqeval).

Метрики:
- char_overlap_metrics  — основная: precision/recall/F1 на уровне СИМВОЛОВ
  (устойчива к многословным ФИО и пунктуации в эталоне).
- span_match_metrics    — на уровне спанов: режим "overlap" (мягкое совпадение)
  и "exact" (точные границы).
- token_fbeta_metrics   — токен-микро F-beta (β=5, метрика соревнования PII),
  только для английского датасета с BIO-разметкой.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

# pair = (gold: list[GoldSpan], pred: list[DetectedEntity])
Pair = tuple[list, list]


def prf(tp: float, fp: float, fn: float, beta: float = 1.0) -> dict:
    """Вернуть precision/recall/F_beta из счётчиков TP/FP/FN."""
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    b2 = beta * beta
    denom = b2 * precision + recall
    f = (1 + b2) * precision * recall / denom if denom else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1" if beta == 1.0 else f"f{beta:g}": f,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _aggregate(tp: dict, fp: dict, fn: dict, support: dict, beta: float = 1.0) -> dict:
    """Собрать per-type / micro / macro из счётчиков по типам."""
    types = sorted(set(tp) | set(fp) | set(fn) | set(support))
    per_type = {}
    for t in types:
        m = prf(tp.get(t, 0), fp.get(t, 0), fn.get(t, 0), beta)
        m["support"] = support.get(t, 0)
        per_type[t] = m
    micro = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()), beta)
    score_key = "f1" if beta == 1.0 else f"f{beta:g}"
    gold_types = [t for t in types if support.get(t, 0) > 0]
    macro = (
        sum(per_type[t][score_key] for t in gold_types) / len(gold_types)
        if gold_types
        else 0.0
    )
    return {"per_type": per_type, "micro": micro, "macro_f1": macro}


def char_overlap_metrics(pairs: Iterable[Pair]) -> dict:
    """Символьные precision/recall/F1 по типам + micro/macro."""
    tp: dict = defaultdict(int)
    fp: dict = defaultdict(int)
    fn: dict = defaultdict(int)
    support: dict = defaultdict(int)

    for gold, pred in pairs:
        gold_by: dict = defaultdict(set)
        pred_by: dict = defaultdict(set)
        for g in gold:
            gold_by[g.type].update(range(g.start, g.end))
            support[g.type] += 1
        for p in pred:
            if p.canonical is None:
                continue
            pred_by[p.canonical].update(range(p.start, p.end))
        for t in set(gold_by) | set(pred_by):
            g_set = gold_by.get(t, set())
            p_set = pred_by.get(t, set())
            inter = len(g_set & p_set)
            tp[t] += inter
            fp[t] += len(p_set) - inter
            fn[t] += len(g_set) - inter
    return _aggregate(tp, fp, fn, support)


def _overlap(a_start, a_end, b_start, b_end) -> bool:
    return not (a_end <= b_start or a_start >= b_end)


def span_match_metrics(pairs: Iterable[Pair], mode: str = "overlap") -> dict:
    """Метрики на уровне спанов. mode="overlap" (мягко) или "exact" (точно)."""
    gold_count: dict = defaultdict(int)
    pred_count: dict = defaultdict(int)
    gold_matched: dict = defaultdict(int)
    pred_matched: dict = defaultdict(int)

    for gold, pred in pairs:
        preds = [p for p in pred if p.canonical is not None]
        for g in gold:
            gold_count[g.type] += 1
            hit = any(
                p.canonical == g.type
                and (
                    (p.start == g.start and p.end == g.end)
                    if mode == "exact"
                    else _overlap(p.start, p.end, g.start, g.end)
                )
                for p in preds
            )
            if hit:
                gold_matched[g.type] += 1
        for p in preds:
            pred_count[p.canonical] += 1
            hit = any(
                p.canonical == g.type
                and (
                    (p.start == g.start and p.end == g.end)
                    if mode == "exact"
                    else _overlap(p.start, p.end, g.start, g.end)
                )
                for g in gold
            )
            if hit:
                pred_matched[p.canonical] += 1

    # tp_recall (gold_matched) и tp_precision (pred_matched) считаем отдельно.
    types = sorted(set(gold_count) | set(pred_count))
    per_type = {}
    for t in types:
        recall = gold_matched[t] / gold_count[t] if gold_count[t] else 0.0
        precision = pred_matched[t] / pred_count[t] if pred_count[t] else 0.0
        denom = precision + recall
        f1 = 2 * precision * recall / denom if denom else 0.0
        per_type[t] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": gold_count[t],
            "pred": pred_count[t],
        }
    g_all, gm_all = sum(gold_count.values()), sum(gold_matched.values())
    p_all, pm_all = sum(pred_count.values()), sum(pred_matched.values())
    micro_r = gm_all / g_all if g_all else 0.0
    micro_p = pm_all / p_all if p_all else 0.0
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    gold_types = [t for t in types if gold_count[t] > 0]
    macro = sum(per_type[t]["f1"] for t in gold_types) / len(gold_types) if gold_types else 0.0
    return {
        "per_type": per_type,
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f},
        "macro_f1": macro,
    }


def _gold_token_types(gold_labels: list[str]) -> list[str]:
    out = []
    for lab in gold_labels:
        if not lab or lab == "O":
            out.append("O")
        else:
            out.append(lab.partition("-")[2])
    return out


def _pred_token_types(token_offsets, preds) -> list[str]:
    """Назначить каждому токену тип по максимально перекрывающему предсказанию."""
    out = ["O"] * len(token_offsets)
    for i, (ts, te) in enumerate(token_offsets):
        best_t, best_ov = "O", 0
        for p in preds:
            if p.canonical is None:
                continue
            ov = min(te, p.end) - max(ts, p.start)
            if ov > best_ov:
                best_ov, best_t = ov, p.canonical
        out[i] = best_t
    return out


def token_fbeta_metrics(docs, preds_per_doc, beta: float = 5.0) -> dict:
    """Токен-микро F_beta (β=5) для EN BIO-датасета.

    docs — список Doc с tokens/token_offsets/gold_labels; preds_per_doc —
    список списков предсказанных сущностей (выровнен по docs).
    """
    tp: dict = defaultdict(int)
    fp: dict = defaultdict(int)
    fn: dict = defaultdict(int)
    support: dict = defaultdict(int)

    for doc, preds in zip(docs, preds_per_doc):
        if not doc.token_offsets or doc.gold_labels is None:
            continue
        gold_t = _gold_token_types(doc.gold_labels)
        pred_t = _pred_token_types(doc.token_offsets, preds)
        for g, p in zip(gold_t, pred_t):
            if g != "O":
                support[g] += 1
            if g != "O" and p == g:
                tp[g] += 1
            else:
                if p != "O":
                    fp[p] += 1
                if g != "O":
                    fn[g] += 1
    return _aggregate(tp, fp, fn, support, beta=beta)

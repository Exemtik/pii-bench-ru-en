"""Прогон детектора по датасету для набора конфигураций → структура метрик.

spaCy вычисляется один раз на корпус (батч) и переиспользуется всеми
конфигурациями — это многократно ускоряет оценку на больших данных.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .. import en_ner, ru_ner
from ..detect import DetectorConfig, detect_with_config, presets, to_gold_comparable
from ..types import Doc, Lang
from . import metrics


def _needs_spacy(lang: Lang, configs: list[DetectorConfig]) -> bool:
    if lang == Lang.EN:
        return any(c.use_spacy for c in configs)
    return any(c.use_ru_spacy for c in configs)


def _precompute_spacy(lang: Lang, docs: list[Doc]):
    texts = [d.text for d in docs]
    if lang == Lang.EN:
        return en_ner.collect_spacy_en_spans_batch(texts)
    return ru_ner.collect_spacy_ru_spans_batch(texts)


def _ctx(text: str, start: int, end: int, pad: int = 25) -> str:
    return text[max(0, start - pad) : end + pad].replace("\n", " ")


def _collect_examples(docs, preds_per_doc, k: int = 4) -> dict:
    """Собрать примеры ложных пропусков (FN) и ложных срабатываний (FP)."""
    fn: dict = defaultdict(list)
    fp: dict = defaultdict(list)
    for doc, preds in zip(docs, preds_per_doc):
        for g in doc.gold:
            if len(fn[g.type]) >= k:
                continue
            if not any(
                p.canonical == g.type and metrics._overlap(p.start, p.end, g.start, g.end)
                for p in preds
            ):
                fn[g.type].append({"text": g.text, "ctx": _ctx(doc.text, g.start, g.end)})
        for p in preds:
            if p.canonical is None or len(fp[p.canonical]) >= k:
                continue
            if not any(
                p.canonical == g.type and metrics._overlap(p.start, p.end, g.start, g.end)
                for g in doc.gold
            ):
                fp[p.canonical].append({"text": p.raw, "ctx": _ctx(doc.text, p.start, p.end)})
    return {"fn": dict(fn), "fp": dict(fp)}


def run_config(
    lang: Lang, docs: list[Doc], cfg: DetectorConfig, spacy_raw=None
) -> dict:
    """Прогнать одну конфигурацию детектора и посчитать все метрики."""
    uses_spacy = cfg.use_spacy if lang == Lang.EN else cfg.use_ru_spacy
    pairs = []
    preds_per_doc = []
    for i, doc in enumerate(docs):
        pre = spacy_raw[i] if (uses_spacy and spacy_raw is not None) else None
        ents = detect_with_config(doc.text, lang, cfg, precomputed_spacy=pre)
        comp = to_gold_comparable(doc.text, ents, lang, merge_names=True)
        preds_per_doc.append(comp)
        pairs.append((doc.gold, comp))

    result = {
        "char": metrics.char_overlap_metrics(pairs),
        "span_overlap": metrics.span_match_metrics(pairs, "overlap"),
        "span_exact": metrics.span_match_metrics(pairs, "exact"),
        "examples": _collect_examples(docs, preds_per_doc),
    }
    if lang == Lang.EN:
        result["token_f5"] = metrics.token_fbeta_metrics(docs, preds_per_doc, beta=5)
    return result


def evaluate_lang(
    lang: Lang, docs: list[Doc], configs: list[DetectorConfig] | None = None, log=print
) -> dict:
    """Оценить все конфигурации для языка и вернуть сводную структуру."""
    configs = configs or presets(lang)
    spacy_raw = None
    if _needs_spacy(lang, configs):
        log(f"  [{lang.value}] предвычисляю spaCy по {len(docs)} документам…")
        spacy_raw = _precompute_spacy(lang, docs)

    support = Counter()
    for d in docs:
        for g in d.gold:
            support[g.type] += 1

    cfg_results = {}
    for cfg in configs:
        log(f"  [{lang.value}] конфигурация: {cfg.name}")
        cfg_results[cfg.name] = run_config(lang, docs, cfg, spacy_raw)

    return {
        "lang": lang.value,
        "n_docs": len(docs),
        "n_gold_spans": int(sum(support.values())),
        "gold_support": dict(support),
        "configs": cfg_results,
    }

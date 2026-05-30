"""Построение параллельного корпуса: оригинал → замаскированный текст.

Для каждого документа формируются ДВЕ маски:
- `masked_gold`  — по эталонной разметке датасета (идеальная маска);
- `masked_pred`  — предсказаниями детектора (наш метод: pymorphy/spaCy/regex).

Обе маски обратимы: detokenize_text(masked_*, token_map_*) == исходный текст.
Полный корпус пишется в data/parallel/ (в .gitignore), маленький sample —
в examples/ (коммитится).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .data import en_loader, ru_loader
from .detect import detect
from .tokenizer import mask_entities
from .types import DetectedEntity, Doc, GoldSpan, Lang

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FULL_DIR = _REPO_ROOT / "data" / "parallel"
DEFAULT_SAMPLE_DIR = _REPO_ROOT / "examples"
_TOKEN_RE = re.compile(r"\[[А-ЯA-ZЁ0-9_]+\]")


def mask_with_gold(text: str, gold: list[GoldSpan]) -> tuple[str, dict]:
    """Маскировать по эталонным спанам. Префикс токена = канонический тип."""
    ents = [
        DetectedEntity(g.start, g.end, text[g.start : g.end], g.type + "_", g.type, "gold")
        for g in gold
    ]
    return mask_entities(text, ents, {})


def mask_with_detector(
    text: str, lang: Lang, precomputed_spacy=None
) -> tuple[str, dict]:
    """Маскировать предсказаниями детектора (как `tokenize_text`, но с батч-spaCy)."""
    ents = detect(
        text,
        lang,
        use_regex=True,
        use_morph=(lang == Lang.RU),
        use_spacy=(lang == Lang.EN),
        precomputed_spacy=precomputed_spacy,
    )
    return mask_entities(text, ents, {})


def doc_to_record(doc: Doc, lang: Lang, precomputed_spacy=None) -> dict:
    """Превратить документ в запись параллельного корпуса."""
    masked_gold, tm_gold = mask_with_gold(doc.text, doc.gold)
    masked_pred, tm_pred = mask_with_detector(doc.text, lang, precomputed_spacy)
    meta = doc.meta or {}
    return {
        "id": meta.get("id") or meta.get("document"),
        "lang": lang.value,
        "domain": meta.get("domain"),
        "text": doc.text,
        "masked_gold": masked_gold,
        "token_map_gold": tm_gold,
        "masked_pred": masked_pred,
        "token_map_pred": tm_pred,
        "n_gold": len(doc.gold),
        "n_pred": len(_TOKEN_RE.findall(masked_pred)),
    }


def build_parallel_corpus(lang: Lang, docs: list[Doc], log=print) -> list[dict]:
    """Построить параллельный корпус для языка (spaCy для EN считается батчем)."""
    precomputed = None
    if lang == Lang.EN:
        from . import en_ner

        log(f"  предвычисляю spaCy по {len(docs)} EN-документам…")
        precomputed = en_ner.collect_spacy_en_spans_batch([d.text for d in docs])

    records = []
    for i, doc in enumerate(docs):
        pre = precomputed[i] if precomputed is not None else None
        records.append(doc_to_record(doc, lang, pre))
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Построить параллельный корпус (оригинал + маскированный текст)."
    )
    parser.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    parser.add_argument("--ru-split", choices=["entity", "domain", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0, help="Лимит EN-документов (0 = все).")
    parser.add_argument("--sample", type=int, default=20, help="Размер sample для examples/.")
    parser.add_argument("--full-dir", default=None)
    parser.add_argument("--sample-dir", default=None)
    args = parser.parse_args(argv)

    full_dir = Path(args.full_dir) if args.full_dir else DEFAULT_FULL_DIR
    sample_dir = Path(args.sample_dir) if args.sample_dir else DEFAULT_SAMPLE_DIR
    langs = ["ru", "en"] if args.lang == "both" else [args.lang]

    for lang in langs:
        if lang == "ru":
            print(f"RU: загрузка (split={args.ru_split})…")
            docs = ru_loader.load(args.ru_split)
            records = build_parallel_corpus(Lang.RU, docs)
        else:
            print(f"EN: загрузка (limit={args.limit or 'все'})…")
            docs = en_loader.load(limit=args.limit)
            records = build_parallel_corpus(Lang.EN, docs)

        full_path = full_dir / f"parallel_{lang}.jsonl"
        write_jsonl(records, full_path)
        sample_path = sample_dir / f"parallel_{lang}_sample.jsonl"
        write_jsonl(records[: args.sample], sample_path)
        print(
            f"{lang.upper()}: {len(records)} записей → {full_path} "
            f"(sample {min(args.sample, len(records))} → {sample_path})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

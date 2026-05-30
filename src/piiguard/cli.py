"""Точка входа CLI `pii-eval`: оценка детектора PII и генерация отчёта.

Примеры:
    pii-eval --lang both
    pii-eval --lang en --limit 2000
    pii-eval --lang ru --ru-split entity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import en_loader, ru_loader
from .evaluation import evaluate_lang
from .evaluation.report import DEFAULT_RESULTS_DIR, write_report
from .types import Lang


def _print_summary(lang: str, res: dict) -> None:
    print(f"\n=== {lang.upper()}: {res['n_docs']} док., {res['n_gold_spans']} спанов ===")
    print(f"{'config':<22}{'char-F1':>9}{'char-P':>9}{'char-R':>9}")
    for name, r in res["configs"].items():
        ch = r["char"]["micro"]
        print(f"{name:<22}{ch['f1']:>9.3f}{ch['precision']:>9.3f}{ch['recall']:>9.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценка качества обнаружения PII (RU/EN).")
    parser.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    parser.add_argument(
        "--ru-split", choices=["entity", "domain", "both"], default="both",
        help="Сплит русского датасета.",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Ограничение числа английских документов (0 = все 13302).",
    )
    parser.add_argument("--out", default=None, help="Каталог для отчёта (по умолч. results/).")
    parser.add_argument("--no-report", action="store_true", help="Не писать REPORT.md/графики.")
    args = parser.parse_args(argv)

    langs = ["ru", "en"] if args.lang == "both" else [args.lang]
    results_by_lang: dict[str, dict] = {}

    for lang in langs:
        if lang == "ru":
            print(f"Загружаю RU (split={args.ru_split})…")
            docs = ru_loader.load(args.ru_split)
            res = evaluate_lang(Lang.RU, docs)
        else:
            print(f"Загружаю EN (limit={args.limit or 'все'})…")
            docs = en_loader.load(limit=args.limit)
            res = evaluate_lang(Lang.EN, docs)
        results_by_lang[lang] = res
        _print_summary(lang, res)

    out_dir = Path(args.out) if args.out else DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(results_by_lang, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nМетрики сохранены: {out_dir / 'metrics.json'}")

    if not args.no_report:
        report_path = write_report(results_by_lang, out_dir)
        print(f"Отчёт сформирован: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

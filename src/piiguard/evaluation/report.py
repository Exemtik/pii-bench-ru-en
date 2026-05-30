"""Генерация отчёта по результатам оценки: results/REPORT.md + графики PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # без GUI
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = _REPO_ROOT / "results"

# Какая конфигурация считается «основной» для каждого языка (для таблиц по типам).
_MAIN_CONFIG = {"ru": "regex+morph", "en": "regex+spacy"}
_NAME_TYPE = {"ru": "NAME", "en": "NAME_STUDENT"}
_LANG_TITLE = {"ru": "Русский (hivetrace/pii-bench)", "en": "Английский (Kaggle pii-external)"}


def _f(x: float) -> str:
    return f"{x:.3f}"


def _overall_table(lang: str, res: dict) -> str:
    en = lang == "en"
    header = "| Конфигурация | char-P | char-R | char-F1 | span-overlap F1 | span-exact F1 |"
    sep = "|---|---|---|---|---|---|"
    if en:
        header += " token-F5 (micro) |"
        sep += "---|"
    rows = [header, sep]
    for name, r in res["configs"].items():
        ch = r["char"]["micro"]
        so = r["span_overlap"]["micro"]
        se = r["span_exact"]["micro"]
        row = (
            f"| `{name}` | {_f(ch['precision'])} | {_f(ch['recall'])} | "
            f"**{_f(ch['f1'])}** | {_f(so['f1'])} | {_f(se['f1'])} |"
        )
        if en:
            tk = r.get("token_f5", {}).get("micro", {})
            row += f" {_f(tk.get('f5', 0.0))} |"
        rows.append(row)
    return "\n".join(rows)


def _per_type_table(lang: str, res: dict) -> str:
    configs = list(res["configs"])
    support = res["gold_support"]
    types = sorted(support, key=lambda t: -support[t])
    header = "| Тип | gold | " + " | ".join(f"`{c}`" for c in configs) + " |"
    sep = "|---|---|" + "---|" * len(configs)
    rows = [header, sep]
    for t in types:
        cells = []
        for c in configs:
            f1 = res["configs"][c]["char"]["per_type"].get(t, {}).get("f1", 0.0)
            cells.append(_f(f1))
        rows.append(f"| {t} | {support[t]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _examples_block(lang: str, res: dict) -> str:
    main = _MAIN_CONFIG[lang]
    if main not in res["configs"]:
        main = list(res["configs"])[-1]
    ex = res["configs"][main]["examples"]
    name_t = _NAME_TYPE[lang]
    out = [f"Примеры для конфигурации `{main}`:", ""]
    fn = ex["fn"].get(name_t, [])
    fp = ex["fp"].get(name_t, [])
    if fn:
        out.append(f"*Пропущенные {name_t} (FN):*")
        for e in fn[:3]:
            out.append(f"- `{e['text']}` — …{e['ctx']}…")
        out.append("")
    if fp:
        out.append(f"*Ложные {name_t} (FP):*")
        for e in fp[:3]:
            out.append(f"- `{e['text']}` — …{e['ctx']}…")
        out.append("")
    return "\n".join(out)


def _plot_overall(results_by_lang: dict, out: Path) -> None:
    langs = list(results_by_lang)
    fig, axes = plt.subplots(1, len(langs), figsize=(6 * len(langs), 4), squeeze=False)
    for ax, lang in zip(axes[0], langs):
        res = results_by_lang[lang]
        names = list(res["configs"])
        vals = [res["configs"][n]["char"]["micro"]["f1"] for n in names]
        ax.bar(names, vals, color="#4C72B0")
        ax.set_title(f"{lang.upper()}: char micro-F1 по конфигурациям")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_per_type(lang: str, res: dict, out: Path) -> None:
    support = res["gold_support"]
    types = sorted(support, key=lambda t: -support[t])
    configs = list(res["configs"])
    import numpy as np

    x = np.arange(len(types))
    width = 0.8 / max(1, len(configs))
    fig, ax = plt.subplots(figsize=(max(8, len(types) * 1.1), 4.5))
    for j, c in enumerate(configs):
        vals = [res["configs"][c]["char"]["per_type"].get(t, {}).get("f1", 0.0) for t in types]
        ax.bar(x + j * width, vals, width, label=c)
    ax.set_xticks(x + width * (len(configs) - 1) / 2)
    ax.set_xticklabels(types, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("char F1")
    ax.set_title(f"{lang.upper()}: char-F1 по типам PII")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def write_report(results_by_lang: dict, out_dir: str | Path | None = None) -> Path:
    """Сформировать results/REPORT.md и PNG-графики. Возвращает путь к REPORT.md."""
    out_dir = Path(out_dir) if out_dir else DEFAULT_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # графики
    _plot_overall(results_by_lang, out_dir / "overall_f1.png")
    for lang, res in results_by_lang.items():
        _plot_per_type(lang, res, out_dir / f"per_type_{lang}.png")

    lines: list[str] = []
    lines.append("# Отчёт о качестве обнаружения PII\n")
    lines.append(
        "Сравнение методов на двух датасетах. **Основная метрика — char-overlap "
        "F1** (на уровне символов): она устойчива к многословным ФИО и к пунктуации "
        "в эталонной разметке. Дополнительно приводятся span-метрики (мягкое и "
        "точное совпадение границ) и для английского — токен-микро F5 (метрика "
        "соревнования PII Data Detection).\n"
    )
    lines.append("![overall](overall_f1.png)\n")

    for lang, res in results_by_lang.items():
        lines.append(f"## {_LANG_TITLE[lang]}\n")
        lines.append(
            f"Документов: **{res['n_docs']}**, размеченных спанов: "
            f"**{res['n_gold_spans']}**.\n"
        )
        lines.append("### Итоговые метрики по конфигурациям\n")
        lines.append(_overall_table(lang, res) + "\n")
        lines.append("### char-F1 по типам PII\n")
        lines.append(f"![per_type_{lang}](per_type_{lang}.png)\n")
        lines.append(_per_type_table(lang, res) + "\n")
        name_t = _NAME_TYPE[lang]
        lines.append(
            f"> Ключевой результат: для типа **{name_t}** char-F1 у `regex_only` "
            f"равен 0 (regex для имён нет), а морфология/NER даёт качественный скачок.\n"
        )
        lines.append("### Примеры ошибок\n")
        lines.append(_examples_block(lang, res) + "\n")

    lines.append("## Ограничения\n")
    lines.append(
        "- **RU:** 10 слитных цифр неоднозначны (ИНН юрлица ↔ паспорт); "
        "контекстные паттерны разводят часть случаев, остальное по умолчанию "
        "относится к паспорту. ADDRESS regex не покрывает — его ловит только "
        "ru_core_news_sm (LOC→ADDRESS).\n"
        "- **EN:** spaCy `en_core_web_sm` часто помечает синтетические имена как "
        "ORG/GPE; режим `aggressive` повышает recall (и token-F5), но снижает "
        "precision. STREET_ADDRESS/USERNAME имеют ограниченный recall; ID_NUM в "
        "данных отсутствует.\n"
    )

    report_path = out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path

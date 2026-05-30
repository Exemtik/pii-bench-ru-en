# pii-bench-ru-en

Двуязычный (русский + английский) **детектор и токенизатор персональных данных
(PII)** с оценкой качества на открытых датасетах.

Ядро русской части — **морфологический анализ** (`pymorphy3`): имя, фамилия и
отчество распознаются по самим словам, без опоры на текстовые метки вроде
«фамилия:». Английские имена распознаёт **spaCy** (`en_core_web_sm`). Форматные
типы (email, телефоны, номера карт, СНИЛС, ИНН, паспорт, токены и т. п.) ловятся
regex-паттернами. Проект измеряет, **насколько хорошо эти методы справляются**, и
сравнивает их с baseline’ами.

## Возможности

- `detect(text, lang)` — единое ядро: возвращает символьные спаны PII
  (regex + морфология/NER), с разрешением перекрытий по приоритету.
- `tokenize_text` / `detokenize_text` — обратимая токенизация: PII заменяется на
  стабильные токены `[ИМЯ_1]`, `[EMAIL_1]`, … со словарём для восстановления.
  Есть хелперы для вложенных структур и сообщений LangChain.
- Оценка качества: precision / recall / F1 по типам, языкам и в целом, со
  сравнением `regex-only` против `regex + морфология/NER`, и **pymorphy3 vs
  `ru_core_news_sm`** на русских ФИО. Отчёт — `results/REPORT.md` + графики.
- Построение **параллельного корпуса** (оригинал → замаскированный текст) с
  двумя масками на запись: по эталонной разметке и предсказаниями детектора.

## Датасеты

Данные **не хранятся** в репозитории (см. `.gitignore`); скачайте их сами.

| Язык | Датасет | Разметка | Типы |
|---|---|---|---|
| RU | [hivetrace/pii-bench](https://huggingface.co/datasets/hivetrace/pii-bench) | символьные спаны | 13 (NAME, PHONE_NUMBER, EMAIL, ADDRESS, BANK_CARD_NUMBER, CVC, INN, KPP, OGRN, OGRNIP, SNILS, PASSPORT_NUMBER, TOKEN) |
| EN | [alejopaullier/pii-external-dataset](https://www.kaggle.com/datasets/alejopaullier/pii-external-dataset) | BIO на токенах | NAME_STUDENT, EMAIL, PHONE_NUM, STREET_ADDRESS, URL_PERSONAL, USERNAME (ID_NUM в данных отсутствует) |

```bash
python scripts/download_data.py          # оба датасета
python scripts/download_data.py --only ru
```

- RU грузится с HuggingFace без авторизации в `data/ru/` (parquet читается через
  **polars** — текущий `pyarrow` эти файлы не открывает).
- EN требует авторизации Kaggle (`kaggle.json`, см.
  <https://www.kaggle.com/docs/api>); если автоскачивание недоступно — скачайте
  `pii_dataset.csv` вручную и положите в `data/en/`.

## Установка

```bash
pip install -e .
# модели spaCy (если ещё не установлены):
python -m spacy download en_core_web_sm
python -m spacy download ru_core_news_sm
```

Python ≥ 3.10. Ключевые зависимости: `pymorphy3`, `spacy`, `polars`, `pandas`,
`matplotlib`, `langchain-core`.

## Быстрый старт

```python
from piiguard import tokenize_text, detokenize_text, detect, Lang

text = "Игорь Петров, тел +79251234567, почта ivan@mail.ru"
masked, token_map = tokenize_text(text)            # lang="ru" по умолчанию
print(masked)
# Игорь -> [ИМЯ_1], Петров -> [ФАМИЛИЯ_1], телефон/почта -> токены
assert detokenize_text(masked, token_map) == text  # обратимо

# Английский (имена через spaCy):
masked_en, tm = tokenize_text("My name is John Smith, email a@b.edu", lang="en")

# Низкоуровневое обнаружение со спанами и типами:
for e in detect(text, Lang.RU):
    print(e.canonical, e.start, e.end, repr(e.raw))
```

## Оценка качества

```bash
pii-eval --lang both                 # после pip install -e .
# или без установки:
python scripts/run_eval.py --lang both
python scripts/run_eval.py --lang en --limit 2000
python scripts/run_eval.py --lang ru --ru-split entity
```

Формируются `results/REPORT.md`, графики `results/*.png` и сырые
`results/metrics.json`.

**Основная метрика — char-overlap F1** (на уровне символов): она честно
оценивает многословные ФИО и расхождения по пунктуации в эталоне. Дополнительно
считаются span-метрики (мягкое/точное совпадение границ) и для английского —
токен-микро F5 (метрика соревнования PII Data Detection).

### Ключевые результаты

<!-- RESULTS:START -->
Полные таблицы и графики — в [results/REPORT.md](results/REPORT.md).

**Русский** (hivetrace/pii-bench, 1810 док., 1667 спанов), char-overlap F1:

| Конфигурация | overall F1 | F1 по `NAME` |
|---|---|---|
| `regex_only` | 0.800 | **0.000** |
| `regex+morph` (pymorphy3) | 0.846 | **0.794** |
| `regex+spacy_ru` (baseline) | 0.897 | 0.910 |
| `regex+morph+spacy_ru` | 0.873 | 0.785 |

**Английский** (Kaggle pii-external, 4434 док., 22226 спанов), char-overlap F1:

| Конфигурация | overall F1 | F1 по `NAME_STUDENT` | token-F5 |
|---|---|---|---|
| `regex_only` | 0.586 | **0.000** | 0.386 |
| `regex+spacy` | 0.745 | **0.728** | 0.727 |
| `regex+spacy_aggr` | 0.703 | 0.637 | 0.765 |

Форматные типы (EMAIL, PHONE, СНИЛС, ИНН, КПП, ОГРН, карты, токены) уже хорошо
покрыты regex (F1 ≈ 0.9–1.0). Имена — это то, ради чего нужны морфология/NER:
без них F1 по именам строго 0. На русском `ru_core_news_sm` опережает pymorphy3
по `NAME` (0.910 vs 0.794) и вдобавок ловит `ADDRESS` (0.507; regex и pymorphy —
0). На английском «агрессивный» режим (ORG/GPE→имя) повышает recall и token-F5,
но снижает precision.
<!-- RESULTS:END -->

Главный вывод: для имён (`NAME` / `NAME_STUDENT`) у `regex-only` F1 = 0 (regex
для имён нет), а морфология (RU) и spaCy (EN) дают качественный скачок — это и
есть мотивация морфологического подхода.

## Параллельный корпус

Параллельный корпус — пары «оригинал → замаскированный текст» для задач
де-идентификации (обучение/дообучение моделей, аугментация, анализ). На каждую
запись формируются **две** маски:

- `masked_gold` — по эталонной разметке датасета (идеальная маска);
- `masked_pred` — предсказаниями детектора (наш метод: pymorphy/spaCy/regex).

Обе обратимы через `token_map_*`. Формат — JSONL, по записи на строку:

```json
{"id": "...", "lang": "ru", "domain": "ADDRESS", "text": "...",
 "masked_gold": "...", "token_map_gold": {"[ADDRESS_1]": "..."},
 "masked_pred": "...", "token_map_pred": {...},
 "n_gold": 1, "n_pred": 0}
```

```bash
pii-corpus --lang both                 # после pip install -e .
python scripts/build_corpus.py --lang en --limit 2000
```

Полный корпус пишется в `data/parallel/` (в `.gitignore`), а небольшие примеры —
в [`examples/`](examples/) (`parallel_ru_sample.jsonl`, `parallel_en_sample.jsonl`)
— коммитятся для наглядности. Сравнение `masked_gold` и `masked_pred` показывает,
где детектор расходится с эталоном (например, RU `ADDRESS` ловит только spaCy, а
английское имя по умолчанию пропускается, если spaCy счёл его `ORG`).

## Методология

- **RU имена → `pymorphy3`.** Каждое слово разбирается морфологически; теги
  `Surn`/`Name`/`Patr` дают фамилию/имя/отчество. Работает на словоформах в любом
  падеже («Игорем Волковым»). Есть блок-лист контекста, чтобы «девичья фамилия
  Петрова» не помечалась автоматически. Соседние компоненты ФИО склеиваются в
  один спан `NAME` для честной оценки.
- **EN имена → spaCy `en_core_web_sm`** (`PERSON` → `NAME_STUDENT`). На
  синтетических именах модель иногда выдаёт `ORG`/`GPE`; режим `aggressive`
  (`--aggressive-names`) учитывает и их — это повышает recall/токен-F5, но
  снижает precision.
- **Форматные типы → regex** с приоритетами для разрешения перекрытий (например,
  11-значный телефон не должен путаться со СНИЛС; длина цифр служит
  дискриминатором типа).
- **`ru_core_news_sm`** подключается как сравнительный baseline для русских имён
  и адресов (`--use-ru-spacy` в API / пресеты оценки).

## Архитектура

```
src/piiguard/
  patterns.py      # PrivacyPattern + RU/EN regex-реестры, pymorphy-функции ФИО
  ru_ner.py        # спаны ФИО из pymorphy + baseline ru_core_news_sm
  en_ner.py        # spaCy en_core_web_sm
  mapping.py       # внутренние метки -> канонические типы датасетов
  detect.py        # единое ядро detect(); токенизация = detect + подстановка
  tokenizer.py     # обратимая токенизация (публичный API сохранён) + mask_entities
  corpus.py        # параллельный корпус (gold + detector маски), команда pii-corpus
  data/            # загрузчики RU (polars) и EN (csv + BIO->спаны)
  evaluation/      # метрики, прогон, генерация отчёта
  cli.py           # команда pii-eval
scripts/           # run_eval.py, build_corpus.py, download_data.py
examples/          # небольшие sample параллельного корпуса (коммитятся)
tests/             # pytest
```

## Ограничения

- **RU:** 10 слитных цифр неоднозначны (ИНН юрлица ↔ паспорт); контекстные
  паттерны разводят часть случаев, остальное по умолчанию относится к паспорту.
  ADDRESS не покрыт regex — его ловит только `ru_core_news_sm`.
- **EN:** spaCy путает синтетические имена с ORG/GPE; STREET_ADDRESS и USERNAME
  имеют ограниченный recall; ID_NUM в данных отсутствует.

## Лицензия

MIT (см. [LICENSE](LICENSE)). Датасеты распространяются по своим лицензиям и в
репозиторий не входят.

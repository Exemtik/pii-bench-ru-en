"""Скачивание исходных датасетов (данные НЕ хранятся в репозитории).

RU (hivetrace/pii-bench) — публичный, без авторизации, через huggingface_hub.
EN (alejopaullier/pii-external-dataset) — Kaggle, нужен kaggle.json
(см. https://www.kaggle.com/docs/api), через kagglehub.

Примеры:
    python scripts/download_data.py            # оба датасета
    python scripts/download_data.py --only ru
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
RU_DIR = _REPO_ROOT / "data" / "ru"
EN_DIR = _REPO_ROOT / "data" / "en"

RU_REPO = "hivetrace/pii-bench"
EN_KAGGLE = "alejopaullier/pii-external-dataset"


def download_ru() -> None:
    """Скачать parquet-файлы русского датасета с HuggingFace Hub."""
    from huggingface_hub import HfApi, hf_hub_download

    RU_DIR.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(RU_REPO, repo_type="dataset")
    parquet = [f for f in files if f.endswith(".parquet")]
    if not parquet:
        raise RuntimeError(f"В {RU_REPO} не найдено parquet-файлов: {files}")
    for fname in parquet:
        path = hf_hub_download(RU_REPO, fname, repo_type="dataset")
        dst = RU_DIR / Path(fname).name
        shutil.copyfile(path, dst)
        print(f"  RU: {dst.name}")
    print(f"RU готов: {RU_DIR}  (читать через polars — pyarrow эти файлы не открывает)")


def download_en() -> None:
    """Скачать csv английского датасета с Kaggle (нужна авторизация kaggle.json)."""
    import kagglehub

    EN_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(kagglehub.dataset_download(EN_KAGGLE))
    csvs = list(cache_dir.glob("*.csv"))
    if not csvs:
        raise RuntimeError(f"В загрузке Kaggle не найдено csv: {list(cache_dir.iterdir())}")
    for src in csvs:
        dst = EN_DIR / src.name
        shutil.copyfile(src, dst)
        print(f"  EN: {dst.name}")
    print(f"EN готов: {EN_DIR}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Скачать датасеты RU/EN.")
    parser.add_argument("--only", choices=["ru", "en"], default=None)
    args = parser.parse_args(argv)

    if args.only in (None, "ru"):
        try:
            download_ru()
        except Exception as exc:  # noqa: BLE001
            print(f"[RU] не удалось скачать: {exc}")
    if args.only in (None, "en"):
        try:
            download_en()
        except Exception as exc:  # noqa: BLE001
            print(
                f"[EN] не удалось скачать: {exc}\n"
                "Проверьте авторизацию Kaggle (kaggle.json) или скачайте вручную:\n"
                f"  https://www.kaggle.com/datasets/{EN_KAGGLE}\n"
                f"  и положите pii_dataset.csv в {EN_DIR}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

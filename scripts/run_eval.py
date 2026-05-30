"""Запуск оценки без установки пакета.

Тонкая обёртка над `piiguard.cli:main`: добавляет src/ в sys.path и вызывает CLI.
После `pip install -e .` доступна также команда `pii-eval`.

    python scripts/run_eval.py --lang both
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from piiguard.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

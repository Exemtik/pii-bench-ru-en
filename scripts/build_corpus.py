"""Построение параллельного корпуса без установки пакета.

Тонкая обёртка над `piiguard.corpus:main`. После `pip install -e .` доступна
также команда `pii-corpus`.

    python scripts/build_corpus.py --lang both
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from piiguard.corpus import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

"""実験で使うカフェ向けの曲の一覧を、人が読めるCSVに書き出す（分析の道具が、実験と同じ曲の集まりを使うため）。

書き出す列：id, artist, song, album, year, lang, popularity, genres, tags
最後に、曲の一覧の識別子（実験の記録の session_start に入るものと同じ）を表示する。

使い方:
    uv run python tools/曲の一覧を書き出す.py 出力先.csv
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.catalog import Catalog  # noqa: E402
from app.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    if len(sys.argv) != 2:
        logger.error("使い方: uv run python tools/曲の一覧を書き出す.py 出力先.csv")
        sys.exit(1)
    out = Path(sys.argv[1])
    cat = Catalog(load_config())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "artist", "song", "album", "year", "lang", "popularity", "genres", "tags"])
        for sid in sorted(cat.songs):
            s = cat.songs[sid]
            w.writerow([s.id, s.artist, s.song, s.album, s.year, s.lang, s.popularity, "|".join(s.genres), "|".join(s.tags)])
    logger.info("%d曲を書き出しました: %s（曲の一覧の識別子 %s）", len(cat.songs), out, cat.fingerprint())


if __name__ == "__main__":
    main()

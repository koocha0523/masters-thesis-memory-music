"""メモリ_加工済み/ のメモリの文字数を数え、200字未満かを調べる（8人の選び方の基準1）。筆者が動かす。

規則2：メモリの中身は画面にもファイルにも出さない。出すのは、番号・文字数・［］で置き換えた数・合否だけ。
数え方（2026-11-16 決定）：AIに渡す形の文章（先頭の「#」の説明書きを除く）の、空白と改行を除いた文字数。
AIに渡すときと同じ読み込み（A-2_パイロット版 の app/memories.py）を使う。

使い方（memory-swap のフォルダで）:
    uv run --project 03_プロトタイプ/検討中/A-2_パイロット版 python 04_実験/実験1_記憶の入れ替え/03_手順/道具/メモリの文字数を数える.py
出力:
    04_実験/実験1_記憶の入れ替え/08_分析/メモリの文字数.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]  # 04_実験/実験1_記憶の入れ替え
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / "03_プロトタイプ" / "検討中" / "A-2_パイロット版"))
from app.memories import MemoryBank  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

MIN_CHARS = 200  # 8人の選び方の基準1
REPLACED = re.compile(r"［[^］]*］")  # 筆者が［名前］のように置き換えた所


def skipped_lines(path: Path) -> int:
    """ファイルの先頭に続く「#」の行の数（AIに渡さない行。0 のはず。1 以上なら本文の見出しが消えていないか確かめる）。"""
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("#"):
            break
        n += 1
    return n


def count(memory_dir: Path) -> list[dict[str, str | int]]:
    bank = MemoryBank(memory_dir)
    rows = []
    for mid in bank.ids():
        n = bank.n_chars(mid)
        rows.append({"memory_id": mid, "文字数": n, "置き換えた数": len(REPLACED.findall(bank.get(mid))),
                     "読み飛ばした先頭の#の行": skipped_lines(memory_dir / f"{mid}.txt"),
                     "基準1（200字以上）": "合" if n >= MIN_CHARS else "外す"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="メモリの文字数だけを数える")
    ap.add_argument("--メモリ", type=Path, default=EXP / "01_刺激" / "メモリ_加工済み", help="メモリのフォルダ")
    ap.add_argument("--出力", type=Path, default=EXP / "08_分析" / "メモリの文字数.csv")
    args = ap.parse_args()
    rows = count(args.メモリ)
    if not rows:
        raise SystemExit(f"メモリがありません: {args.メモリ}")
    args.出力.parent.mkdir(parents=True, exist_ok=True)
    with args.出力.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        logger.info("  %s  %5d字  置き換え %d  %s%s", r["memory_id"], r["文字数"], r["置き換えた数"], r["基準1（200字以上）"],
                    f"  ※先頭の#の行 {r['読み飛ばした先頭の#の行']} 行をAIに渡していない" if r["読み飛ばした先頭の#の行"] else "")
    n_ok = sum(r["基準1（200字以上）"] == "合" for r in rows)
    logger.info("メモリ %d件のうち、200字以上 %d件、200字未満（外す）%d件", len(rows), n_ok, len(rows) - n_ok)
    logger.info("書き出し: %s", args.出力)


if __name__ == "__main__":
    main()

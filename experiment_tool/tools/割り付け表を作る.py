"""割り付け表を作る（実験の前に1回だけ。あとで変えない）。

条件（メモリなし／他人のメモリ）× カフェの順番（A→B／B→A）の4通りを、4人ごとの区切り（ブロック）に
1回ずつ入れ、区切りの中の順番を無作為にする。他人のメモリは、使えるメモリの中から偏らないように無作為に選ぶ。
表がすでにあるときは、上書きしない。

使い方:
    uv run python tools/割り付け表を作る.py --人数 8 --種 20261114
本実験（選んだメモリだけを使う）:
    uv run python tools/割り付け表を作る.py --人数 40 --種 <種> --頭文字 S \
        --使うメモリ ../../../04_実験/実験1_記憶の入れ替え/08_分析/メモリ8人の選び方_結果.csv
すでにある表を、同じ種のまま延ばす（締切まで来た人を全員受け付ける）:
    uv run python tools/割り付け表を作る.py --人数 200 --種 20261119 --頭文字 S --延ばす \
        --使うメモリ ../../../04_実験/実験1_記憶の入れ替え/08_分析/メモリ8人の選び方_結果.csv
    （同じ種・同じメモリなら、前から順に同じ行ができる。いまの表の行が1行でも違えば、何も書かずに止まる。
      前の表は 99_保管庫 に写しを残す）
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import load_config  # noqa: E402
from app.memories import MemoryBank  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

CELLS = [("none", "AB"), ("none", "BA"), ("other", "AB"), ("other", "BA")]


def make_table(n: int, seed: int, memory_ids: list[str], prefix: str) -> list[dict[str, str]]:
    """割り付け表の行を作る。"""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    pool: list[str] = []
    n_blocks = -(-n // len(CELLS))
    for b in range(n_blocks):
        cells = CELLS[:]
        rng.shuffle(cells)
        for i, (cond, order) in enumerate(cells):
            if len(rows) >= n:
                break
            mem = ""
            if cond == "other":
                if not pool:  # すべてのメモリを一巡させてから、また混ぜる（偏らないように）
                    pool = memory_ids[:]
                    rng.shuffle(pool)
                mem = pool.pop()
            rows.append({"participant_id": f"{prefix}{len(rows) + 1:03d}", "block": str(b + 1),
                         "position_in_block": str(i + 1), "condition": cond, "cafe_order": order,
                         "memory_id": mem, "seed": str(seed)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="割り付け表を作る")
    ap.add_argument("--人数", type=int, required=True)
    ap.add_argument("--種", type=int, required=True, help="無作為の種（記録に残す）")
    ap.add_argument("--頭文字", default="P", help="参加者IDの頭文字（パイロットは P）")
    ap.add_argument("--使うメモリ", type=Path, default=None,
                    help="メモリ8人を選ぶ.py の結果の CSV。「選ぶ」のメモリだけを配る（なければ、置き場所のメモリをすべて配る）")
    ap.add_argument("--延ばす", action="store_true", help="すでにある表を、同じ種のまま --人数 まで延ばす（前の行は変えない）")
    args = ap.parse_args()

    cfg = load_config()
    out: Path = cfg.assignment_file
    if out.exists() and not args.延ばす:
        logger.error("割り付け表はもうあります。上書きしません: %s（延ばすときは --延ばす）", out)
        sys.exit(1)
    if args.延ばす and not out.exists():
        logger.error("延ばす表がありません: %s", out)
        sys.exit(1)
    ids = MemoryBank(cfg.memory_dir).ids()
    if args.使うメモリ:
        with args.使うメモリ.open(encoding="utf-8") as f:
            picked = [r["memory_id"] for r in csv.DictReader(f) if r["選ぶ"] == "選ぶ"]
        missing = [m for m in picked if m not in ids]
        if missing:
            logger.error("選んだメモリが置き場所にありません: %s", " ".join(missing))
            sys.exit(1)
        ids = picked
    if not ids:
        logger.error("使えるメモリがありません: %s", cfg.memory_dir)
        sys.exit(1)
    rows = make_table(args.人数, args.種, ids, args.頭文字)
    if args.延ばす:
        extend(out, rows, args.種, len(ids))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as f:  # "x"：すでにあれば失敗する
        f.write(f"# 作成 {datetime.now().isoformat(timespec='seconds')} 種 {args.種} メモリ {len(ids)}件\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    logger.info("割り付け表を作りました: %s（%d人）", out, len(rows))
    for r in rows:
        logger.info("  %s 区切り%s %s %s %s", r["participant_id"], r["block"], r["condition"], r["cafe_order"],
                    r["memory_id"] or "-")


def extend(out: Path, rows: list[dict[str, str]], seed: int, n_mem: int) -> None:
    """いまの表が新しい表の先頭と1行残らず同じときだけ、新しい表に差し替える。"""
    import os
    import shutil
    with out.open(encoding="utf-8") as f:
        lines = f.read().splitlines()
    header_notes = [ln for ln in lines if ln.startswith("#")]
    old = list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))
    if len(rows) <= len(old):
        logger.error("いまの表は %d行あります。それより多い --人数 を指定してください", len(old))
        sys.exit(1)
    for i, (a, b) in enumerate(zip(old, rows), 1):
        if {k: a.get(k, "") for k in b} != b:
            logger.error("%d行目が違います（種・メモリ・頭文字が前と同じか確かめてください）。何も書きませんでした\n  いま: %s\n  新: %s", i, a, b)
            sys.exit(1)
    keep = Path(__file__).resolve().parents[4] / "99_保管庫" / "延ばす前の割り付け表"  # 研究のフォルダの 99_保管庫
    keep.mkdir(parents=True, exist_ok=True)
    backup = keep / f"{out.stem}_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{len(old)}行{out.suffix}"
    shutil.copy2(out, backup)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for ln in header_notes:
            f.write(ln + "\n")
        f.write(f"# 延ばした {datetime.now().isoformat(timespec='seconds')} 種 {seed} メモリ {n_mem}件 {len(old)}行 → {len(rows)}行（前の {len(old)}行は同じ）\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)  # 入口が読んでいる最中でも、半端な表を見せない
    logger.info("割り付け表を延ばしました: %s（%d行 → %d行。前の表の写し: %s）", out, len(old), len(rows), backup)


if __name__ == "__main__":
    main()
